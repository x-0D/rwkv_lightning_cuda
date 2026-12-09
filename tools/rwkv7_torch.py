#!/usr/bin/env python3
"""Engine-faithful fp32 reference for RWKV-7 g1m blocks (numpy only).

Mirrors the CUDA backend math in `cuda/modeling_rwkv7` exactly:

* token-shift mixes with per-channel vectors (`att.x_r..x_g`, `ffn.x_k`);
* full C2C `att.receptance/key/value/output`;
* low-rank paths `w1/w2` (tanh), `a1/a2`, `g1/g2` (sigmoid), `v1/v2`
  (layer > 0, lerped against the layer-0 value stream `v_first`);
* `kk_a_gate`: head-l2-normalized `kk = k*k_k`, `av = sigmoid(a0 + a12)`,
  `new_k = k*(av*k_a + 1 - k_a)`, `neg_kk = -kk`, `kka = kk*av`;
* WKV-7 recurrence with the engine decay
  `w_eff(w) = 2**(-0.8750387749145276 / (1 + 2**(-1.4426950408889634*w)))`,
  state update `s = s*w_eff + v*new_k + sa*kka`, `sa = sum_j s[j]*neg_kk[j]`,
  output `y = state^T @ r`;
* head-local LayerNorm (`att.ln_x`, eps 6.4e-4) with the `r*k*r_k*v`
  residual and the `g` gate;
* FFN `value(relu^2(key(mixed)))` with `mixed` the token-shifted ln2 stream.

The reference runs the full sequence per call (prefill semantics; shift
states start at zero exactly like the engine's freshly zeroed state). All
math in float32 — bf16 activations are what produced NaNs in earlier
experiments, hence fp32-only here.

Also provides:
* a dependency-free `.pth` (torch zip) reader — real g1m checkpoints load
  without installing torch;
* a `WorldTokenizer` with a byte-level fallback so tests run without the
  65,536-entry world vocab file;
* `donor_ffn_group_masses` used by MoEfication calibration.
"""

from __future__ import annotations

import io
import json
import os
import pickle
import zipfile
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from strata_safetensors import bf16_bytes_to_f32, load as st_load

EPS_LN = 1e-5
EPS_LNX = 6.4e-4
KK_EPS = 1e-12
HEAD_SIZE = 64
W_SCALE_LOG2_E = -0.8750387749145276
NLOG2_E = -1.4426950408889634


def decay_w(w: np.ndarray) -> np.ndarray:
    """Engine WKV decay: exp2(W_SCALE_LOG2_E / (1 + exp2(NLOG2_E * w)))."""
    return np.exp2(W_SCALE_LOG2_E / (1.0 + np.exp2(NLOG2_E * w)))


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Overflow-stable logistic."""
    z = np.exp(-np.abs(x))
    return np.where(x >= 0, 1.0 / (1.0 + z), z / (1.0 + z))


def layernorm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float) -> np.ndarray:
    mu = x.mean(axis=-1, keepdims=True)
    d = x - mu
    var = (d * d).mean(axis=-1, keepdims=True)
    return d / np.sqrt(var + eps) * weight + bias


def relu_square(x: np.ndarray) -> np.ndarray:
    return np.square(np.maximum(x, 0.0))


# ---------------------------------------------------------------------------
# Checkpoint loading (.pth torch zip or .safetensors)
# ---------------------------------------------------------------------------

_STORAGE_DTYPES = {
    "FloatStorage": np.dtype("<f4"),
    "HalfStorage": np.dtype("<f2"),
    "BFloat16Storage": "<u2",  # widened after read
    "DoubleStorage": np.dtype("<f8"),
    "IntStorage": np.dtype("<i4"),
    "LongStorage": np.dtype("<i8"),
}


class _NdArrayStorage:
    """Stand-in for a torch storage: flat numpy array (bf16 kept raw u2)."""

    def __init__(self, array: np.ndarray) -> None:
        self.array = array


def _rebuild_tensor(storage, storage_offset, size, stride, *args):
    base = storage.array
    itemsize = base.dtype.itemsize
    if storage_offset:
        base = base[storage_offset:]
    if not len(size):
        return base[:1].reshape(())
    strides = [int(st) * itemsize for st in stride]
    view = np.lib.stride_tricks.as_strided(base, shape=tuple(size), strides=strides)
    return np.ascontiguousarray(view)


class _TorchUnpickler(pickle.Unpickler):
    def __init__(self, file, archive: zipfile.ZipFile, prefix: str) -> None:
        super().__init__(file)
        self._archive = archive
        self._prefix = prefix
        self._cache: Dict[str, _NdArrayStorage] = {}

    def _read_storage(self, key: str, dtype_name: str) -> _NdArrayStorage:
        if key in self._cache:
            return self._cache[key]
        raw = self._archive.read(f"{self._prefix}data/{key}")
        if dtype_name == "BFloat16Storage":
            arr = bf16_bytes_to_f32(raw)
        elif dtype_name in _STORAGE_DTYPES:
            arr = np.frombuffer(raw, dtype=_STORAGE_DTYPES[dtype_name]).copy()
        else:
            raise ValueError(f"unsupported torch storage type {dtype_name}")
        store = _NdArrayStorage(arr)
        self._cache[key] = store
        return store

    def persistent_load(self, pid):  # noqa: D102
        # pid is ('storage', storage_type, key, location, device...)
        kind = pid[0]
        if kind != "storage":
            raise ValueError(f"unsupported persistent object {kind!r}")
        dtype_name = str(pid[1]).rsplit(".", 1)[-1]
        key = str(pid[2])
        return self._read_storage(key, dtype_name)

    def find_class(self, module, name):  # noqa: D102
        if module.startswith("torch") and name.endswith("Storage"):
            return name  # opaque marker, resolved by persistent_load
        if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
            return _rebuild_tensor
        return super().find_class(module, name)


def load_pth(path: str) -> Dict[str, np.ndarray]:
    """Read a torch zip checkpoint into {name: float32 ndarray}."""
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        pkl_name = None
        prefix = ""
        for candidate in ("archive/data.pkl", "data.pkl"):
            if candidate in names:
                pkl_name = candidate
                prefix = candidate.rsplit("data.pkl", 1)[0]
                break
        if pkl_name is None:
            raise ValueError(f"{path}: not a torch zip checkpoint (no data.pkl)")
        with zf.open(pkl_name) as fh:
            unpickler = _TorchUnpickler(fh, zf, prefix)
            obj = unpickler.load()
    if not isinstance(obj, dict):
        raise ValueError(f"{path}: unexpected pickle root {type(obj)!r}")
    out: Dict[str, np.ndarray] = {}
    for key, value in obj.items():
        arr = getattr(value, "array", value)
        if not isinstance(arr, np.ndarray):
            raise ValueError(f"{path}: tensor {key} did not rebuild to ndarray")
        if arr.dtype in (np.dtype("<u2"), np.dtype(">u2")):
            arr = bf16_bytes_to_f32(arr.tobytes()).reshape(arr.shape)
        elif arr.dtype not in (np.float32, np.float16, np.float64):
            arr = arr.astype(np.float32)
        out[str(key)] = np.ascontiguousarray(arr, dtype=np.float32)
    return out


def load_state_dict(path: str) -> Dict[str, np.ndarray]:
    """Load .pth or .safetensors as float32 numpy tensors."""
    if path.endswith(".safetensors"):
        tensors, _ = st_load(path)
        return {k: np.asarray(v, dtype=np.float32) for k, v in tensors.items()}
    return load_pth(path)


@dataclass
class RWKV7Dims:
    d: int
    layers: int
    f: int
    heads: int
    vocab: int
    head_size: int = HEAD_SIZE

    @property
    def rank(self) -> int:
        return self.d // 16


def infer_dims(sd: Mapping[str, np.ndarray]) -> RWKV7Dims:
    d = int(sd["emb.weight"].shape[1])
    vocab = int(sd["emb.weight"].shape[0])
    layers = 0
    while f"blocks.{layers}.ln1.weight" in sd:
        layers += 1
    f = int(sd["blocks.0.ffn.key.weight"].shape[0])
    heads = d // HEAD_SIZE
    return RWKV7Dims(d=d, layers=layers, f=f, heads=heads, vocab=vocab)


# ---------------------------------------------------------------------------
# World tokenizer
# ---------------------------------------------------------------------------


class WorldTokenizer:
    """World vocab tokenizer (greedy longest match) with byte fallback.

    The real `rwkv_vocab_v20230424.txt` holds one JSON string per line; when
    the file is absent the tokenizer degrades to raw bytes so the pipeline
    stays runnable (and testable) without the 65536-entry vocab.
    """

    def __init__(self, vocab_path: Optional[str] = None) -> None:
        self.id_to_bytes: List[bytes] = []
        self.byte_to_id: Dict[bytes, int] = {}
        if vocab_path and os.path.exists(vocab_path):
            with open(vocab_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.rstrip("\n")
                    if not line:
                        continue
                    try:
                        piece = json.loads(line)
                    except json.JSONDecodeError:
                        piece = line
                    token = piece.encode("utf-8") if isinstance(piece, str) else str(piece).encode("utf-8")
                    if token not in self.byte_to_id:
                        self.byte_to_id[token] = len(self.id_to_bytes)
                        self.id_to_bytes.append(token)
        if not self.id_to_bytes:
            self.id_to_bytes = [bytes([i]) for i in range(256)]
            self.byte_to_id = {bytes([i]): i for i in range(256)}
        self.lengths = sorted({len(t) for t in self.id_to_bytes if t}, reverse=True)

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_bytes)

    def encode(self, text: str) -> List[int]:
        data = text.encode("utf-8")
        ids: List[int] = []
        i = 0
        while i < len(data):
            for length in self.lengths:
                if length and data[i:i + length] in self.byte_to_id:
                    ids.append(self.byte_to_id[data[i:i + length]])
                    i += length
                    break
            else:
                ids.append(data[i])  # raw byte fallback
                i += 1
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        chunks = []
        for token in ids:
            if 0 <= token < len(self.id_to_bytes):
                chunks.append(self.id_to_bytes[token])
            elif 0 <= token < 256:
                chunks.append(bytes([token]))
        return b"".join(chunks).decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Reference forward
# ---------------------------------------------------------------------------


class RWKV7Reference:
    """Full-precision reference forward for a dense g1m checkpoint."""

    def __init__(self, sd: Mapping[str, np.ndarray], dims: Optional[RWKV7Dims] = None) -> None:
        self.sd = {k: np.asarray(v, dtype=np.float32) for k, v in sd.items()}
        self.dims = dims or infer_dims(self.sd)
        if self.dims.head_size != HEAD_SIZE:
            raise ValueError("reference assumes the engine's 64-wide heads")

    def _t(self, layer: int, suffix: str) -> np.ndarray:
        return self.sd[f"blocks.{layer}.{suffix}"]

    def forward(
        self,
        tokens: Sequence[int],
        experts=None,
        collect_ln2: bool = False,
        collect_final_x: bool = False,
    ):
        """Run the full sequence; returns (logits [T, vocab], collected dict).

        `experts` is an object exposing `residual(backbone_layer, ln2_out)`
        (see tools/strata_surgery.StrataExpertPack). `collect_ln2` gathers the
        per-backbone-layer ln2 stream for MoEfication calibration;
        `collect_final_x` exposes the pre-ln_out residual stream so tests can
        verify expert contributions exactly.
        """
        dims = self.dims
        d, f, heads, n = dims.d, dims.f, dims.heads, dims.head_size
        emb = self.sd["emb.weight"]
        x_raw = layernorm(emb[np.asarray(tokens, dtype=np.int64)], self.sd["blocks.0.ln0.weight"],
                          self.sd["blocks.0.ln0.bias"], EPS_LN)
        collected: Dict[int, np.ndarray] = {}
        if collect_final_x:
            collected["final_x"] = None  # filled after the layer loop
        for layer in range(dims.layers):
            x_ln1 = layernorm(x_raw, self._t(layer, "ln1.weight"), self._t(layer, "ln1.bias"), EPS_LN)
            shifted = np.concatenate([np.zeros_like(x_ln1[:1]), x_ln1[:-1]], axis=0)

            def mix(vec: np.ndarray) -> np.ndarray:
                return x_ln1 + (shifted - x_ln1) * vec

            xr = mix(self._t(layer, "att.x_r"))
            xw = mix(self._t(layer, "att.x_w"))
            xk = mix(self._t(layer, "att.x_k"))
            xv = mix(self._t(layer, "att.x_v"))
            xa = mix(self._t(layer, "att.x_a"))
            xg = mix(self._t(layer, "att.x_g"))

            r = xr @ self._t(layer, "att.receptance.weight").T
            k = xk @ self._t(layer, "att.key.weight").T
            v = xv @ self._t(layer, "att.value.weight").T
            w_raw = np.tanh(xw @ self._t(layer, "att.w1")) @ self._t(layer, "att.w2") + self._t(layer, "att.w0")
            a12 = (xa @ self._t(layer, "att.a1")) @ self._t(layer, "att.a2")
            g_gate = sigmoid(xg @ self._t(layer, "att.g1")) @ self._t(layer, "att.g2")

            r_h = r.reshape(-1, heads, n)
            k_h = k.reshape(-1, heads, n)
            v_h = v.reshape(-1, heads, n)
            kk_scale = self._t(layer, "att.k_k").reshape(heads, n)
            u = k_h * kk_scale
            norm = np.sqrt(np.maximum((u * u).sum(axis=2, keepdims=True), KK_EPS * KK_EPS))
            kk = u / np.maximum(norm, KK_EPS)
            a0_h = self._t(layer, "att.a0").reshape(heads, n)
            av = sigmoid(a0_h + a12.reshape(-1, heads, n))
            k_a_h = self._t(layer, "att.k_a").reshape(heads, n)
            new_k = k_h * (av * k_a_h + (1.0 - k_a_h))
            neg_kk = -kk
            kka = kk * av

            if layer > 0:
                v12 = (xv @ self._t(layer, "att.v1")) @ self._t(layer, "att.v2")
                v_gate = sigmoid(self._t(layer, "att.v0") + v12).reshape(-1, heads, n)
                v_use = v_h + (v_first - v_h) * v_gate
            else:
                v_first = v_h
                v_use = v_h

            w_e = decay_w(w_raw).reshape(-1, heads, n)
            r_k_h = self._t(layer, "att.r_k").reshape(heads, n)
            tokens_n = len(tokens)
            state = np.zeros((heads, n, n), dtype=np.float32)
            y = np.zeros((tokens_n, heads, n), dtype=np.float32)
            for ti in range(tokens_n):
                sa = np.einsum("hjv,hj->hv", state, neg_kk[ti])
                state = (
                    state * w_e[ti][:, :, None]
                    + new_k[ti][:, :, None] * v_use[ti][:, None, :]
                    + sa[:, None, :] * kka[ti][:, :, None]
                )
                y[ti] = np.einsum("hjv,hj->hv", state, r_h[ti])

            y_ln = layernorm(y, self._t(layer, "att.ln_x.weight").reshape(heads, n),
                             self._t(layer, "att.ln_x.bias").reshape(heads, n), EPS_LNX)
            rkv = np.einsum("thc,thc,hc->th", r_h, new_k, r_k_h)
            y2 = (y_ln + rkv[..., None] * v_use) * g_gate.reshape(-1, heads, n)
            att_out = y2.reshape(tokens_n, d) @ self._t(layer, "att.output.weight").T

            after_att = x_raw + att_out
            ln2_out = layernorm(after_att, self._t(layer, "ln2.weight"), self._t(layer, "ln2.bias"), EPS_LN)
            if collect_ln2:
                collected[layer] = ln2_out.copy()
            shifted2 = np.concatenate([np.zeros_like(ln2_out[:1]), after_att[:-1]], axis=0)
            mixed = ln2_out + (shifted2 - ln2_out) * self._t(layer, "ffn.x_k")
            hid = mixed @ self._t(layer, "ffn.key.weight").T
            cmix = relu_square(hid) @ self._t(layer, "ffn.value.weight").T
            if experts is not None:
                cmix = cmix + experts.residual(layer, ln2_out)
            x_raw = after_att + cmix
        if collect_final_x:
            collected["final_x"] = x_raw.copy()
        final = layernorm(x_raw, self.sd["ln_out.weight"], self.sd["ln_out.bias"], EPS_LN)
        logits = final @ self.sd["head.weight"].T
        return logits, (collected if (collect_ln2 or collect_final_x) else None)


def donor_ffn_group_masses(
    donor: RWKV7Reference,
    layer: int,
    grafted_input: np.ndarray,
    group_bounds: Sequence[int],
) -> np.ndarray:
    """Per-group relu^2 mass of a donor FFN for grafted inputs [T, d_bb].

    The graft premise feeds `[x_bb; 0]` to the donor, so only the first
    d_bb columns of the donor key contribute — masses are exact for the
    grafted subspace.
    """
    d_bb = grafted_input.shape[-1]
    key = donor.sd[f"blocks.{layer}.ffn.key.weight"]
    d_ex = key.shape[1]
    if d_ex < d_bb:
        raise ValueError("backbone wider than donor")
    padded = np.concatenate([grafted_input, np.zeros((grafted_input.shape[0], d_ex - d_bb),
                                                     dtype=grafted_input.dtype)], axis=1)
    pre = padded @ key.T
    act = relu_square(pre)
    return np.stack([act[:, group_bounds[i]:group_bounds[i + 1]].sum(axis=1)
                     for i in range(len(group_bounds) - 1)], axis=1)


# ---------------------------------------------------------------------------
# Lazy tensor access (pack building must not load a 27 GB donor at once)
# ---------------------------------------------------------------------------


@dataclass
class TensorMeta:
    name: str
    dtype: str          # "F32" / "F16" / "BF16" / "I64" / "I32" / torch storage
    shape: Tuple[int, ...]
    storage_key: str    # pth: zip key ("0", "1", ...); safetensors: name
    storage_offset: int  # elements
    stride: Tuple[int, ...]


def _storage_numpy(raw: bytes, dtype_name: str) -> np.ndarray:
    if dtype_name == "BFloat16Storage":
        return bf16_bytes_to_f32(raw)
    if dtype_name in _STORAGE_DTYPES and _STORAGE_DTYPES[dtype_name] == "<u2":
        return bf16_bytes_to_f32(raw)
    if dtype_name in _STORAGE_DTYPES:
        return np.frombuffer(raw, dtype=_STORAGE_DTYPES[dtype_name]).copy()
    raise ValueError(f"unsupported storage dtype {dtype_name}")


def pth_tensor_index(path: str) -> Dict[str, TensorMeta]:
    """Index a torch zip checkpoint without reading tensor payloads."""

    def record(storage, offset, size, stride, *args):
        meta = TensorMeta(name="", dtype="", shape=tuple(int(s) for s in size),
                          storage_key=str(getattr(storage, "key", "")),
                          storage_offset=int(offset), stride=tuple(int(s) for s in stride))
        meta.dtype = getattr(storage, "dtype_name", "")
        return meta

    with zipfile.ZipFile(path) as zf:
        pkl_name = next((c for c in ("archive/data.pkl", "data.pkl") if c in zf.namelist()), None)
        if pkl_name is None:
            raise ValueError(f"{path}: not a torch zip checkpoint")
        prefix = pkl_name.rsplit("data.pkl", 1)[0]

        class StorageStub:
            def __init__(self, key: str, dtype_name: str) -> None:
                self.key = key
                self.dtype_name = dtype_name
                self.array = np.zeros(0, dtype=np.float32)

        class IndexUnpickler(pickle.Unpickler):
            def __init__(self, file) -> None:
                super().__init__(file)

            def persistent_load(self, pid):
                return StorageStub(str(pid[2]), str(pid[1]).rsplit(".", 1)[-1])

            def find_class(self, module, name):
                if module.startswith("torch") and name.endswith("Storage"):
                    return name
                if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
                    return record
                return super().find_class(module, name)

        with zf.open(pkl_name) as fh:
            obj = IndexUnpickler(fh).load()
    index: Dict[str, TensorMeta] = {}
    if not isinstance(obj, dict):
        raise ValueError(f"{path}: unexpected pickle root")
    for name, meta in obj.items():
        meta.name = str(name)
        index[meta.name] = meta
    return index


def pth_read_tensor(path: str, meta: TensorMeta) -> np.ndarray:
    """Read one tensor from a torch zip checkpoint (fp32 for floats)."""
    with zipfile.ZipFile(path) as zf:
        raw = zf.read(f"{'archive/' if 'archive/' in zf.namelist() else ''}data/{meta.storage_key}")
    arr = _storage_numpy(raw, meta.dtype)
    flat = arr[meta.storage_offset:]
    if not meta.shape:
        return flat[:1].reshape(()).astype(np.float32)
    strides = [int(st) * arr.dtype.itemsize for st in meta.stride]
    view = np.lib.stride_tricks.as_strided(flat, shape=meta.shape, strides=strides)
    return np.ascontiguousarray(view, dtype=np.float32)


def safetensors_index(path: str) -> Dict[str, TensorMeta]:
    """Index a safetensors file (header only)."""
    from strata_safetensors import read_header
    header, _, _ = read_header(path)
    index: Dict[str, TensorMeta] = {}
    for name, rec in header.items():
        if name == "__metadata__":
            continue
        index[name] = TensorMeta(name=name, dtype=rec["dtype"], shape=tuple(rec["shape"]),
                                 storage_key=name, storage_offset=0, stride=())
    return index


def safetensors_read_tensor(path: str, meta: TensorMeta) -> np.ndarray:
    from strata_safetensors import load as _st_load
    tensors, _ = _st_load(path, names=[meta.name])
    return np.asarray(tensors[meta.name], dtype=np.float32)


def lazy_read_tensor(path: str, name: str) -> np.ndarray:
    """Read a single tensor from .pth or .safetensors by name."""
    if path.endswith(".safetensors"):
        return safetensors_read_tensor(path, safetensors_index(path)[name])
    return pth_read_tensor(path, pth_tensor_index(path)[name])
