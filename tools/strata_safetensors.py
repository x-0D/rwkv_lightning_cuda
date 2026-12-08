#!/usr/bin/env python3
"""Minimal safetensors reader/writer (numpy only, no external deps).

Supports the subset of dtypes the Strata-MoE pipeline needs: F32, F16, BF16
and I64.  BF16 arrays are widened to float32 on load (numpy has no native
bf16); the raw bytes are preserved when saving bf16 tensors.

The header JSON is exposed verbatim so packs can carry the Strata manifest in
`__metadata__` exactly like the C++ runtime expects.
"""

from __future__ import annotations

import json
import struct
from typing import BinaryIO, Dict, Iterable, List, Mapping, Tuple

import numpy as np

_MAGIC = b"b16s"  # only used internally for error messages

_DTYPE_TO_NUMPY = {
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "I64": np.dtype("<i8"),
    "I32": np.dtype("<i4"),
}

# Sizes in bytes per element for dtypes we may write (bf16 handled specially).
_DTYPE_SIZES = {"F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4}


def bf16_bytes_to_f32(raw: bytes | np.ndarray) -> np.ndarray:
    """Widen raw little-endian bf16 bytes to float32."""
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype("<u4") << np.uint32(16)
    return u32.view("<f4")


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Round float32 to bf16 (round-to-nearest-even) and return raw bytes."""
    a = np.ascontiguousarray(arr, dtype="<f4")
    u32 = a.view("<u4").astype(np.uint64)
    lsb = (u32 >> np.uint64(16)) & np.uint64(1)
    rounded = u32 + np.uint64(0x7FFF) + lsb
    out = (rounded >> np.uint64(16)).astype("<u2")
    return out.tobytes()


def _numpy_to_dtype(arr: np.ndarray) -> str:
    if arr.dtype == np.dtype("<f4") or arr.dtype == np.dtype(">f4") or arr.dtype == np.float32:
        return "F32"
    if arr.dtype == np.float16:
        return "F16"
    if arr.dtype == np.int64:
        return "I64"
    if arr.dtype == np.int32:
        return "I32"
    raise ValueError(f"unsupported dtype for safetensors: {arr.dtype}")


def save(path: str, tensors: Mapping[str, np.ndarray], metadata: Mapping[str, object] | None = None,
         bf16_names: Iterable[str] = ()) -> None:
    """Write a safetensors file.

    `bf16_names` lists tensor names to store as bf16 (converted from f32 via
    round-to-nearest-even); everything else keeps its numpy dtype.
    """
    bf16 = set(bf16_names)
    blobs: List[bytes] = []
    header: Dict[str, object] = {}
    offset = 0
    ordered: List[Tuple[str, np.ndarray]] = sorted(tensors.items())
    if metadata:
        header["__metadata__"] = {
            k: (v if isinstance(v, str) else json.dumps(v))
            for k, v in sorted(metadata.items())
        }
    for name, arr in ordered:
        if name in bf16:
            data = f32_to_bf16_bytes(np.asarray(arr, dtype=np.float32))
            dtype = "BF16"
        else:
            dtype = _numpy_to_dtype(arr)
            data = np.ascontiguousarray(arr, dtype=_DTYPE_TO_NUMPY[dtype]).tobytes()
        nbytes = len(data)
        header[name] = {
            "dtype": dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        blobs.append(data)
        offset += nbytes
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - len(header_bytes) % 8) % 8
    header_bytes += b" " * pad
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for blob in blobs:
            fh.write(blob)


def read_header(path: str) -> Tuple[dict, int, int]:
    """Return (header_dict, data_start_byte, file_size) without loading data."""
    size = __import__("os").path.getsize(path)
    with open(path, "rb") as fh:
        raw = fh.read(8)
        if len(raw) != 8:
            raise ValueError("truncated safetensors header length")
        (hlen,) = struct.unpack("<Q", raw)
        if hlen <= 0 or 8 + hlen > size:
            raise ValueError("safetensors header length out of range")
        header = json.loads(fh.read(hlen).decode("utf-8"))
    return header, 8 + hlen, size


def load(path: str, names: Iterable[str] | None = None) -> Tuple[Dict[str, np.ndarray], dict]:
    """Load tensors (bf16 widened to f32) and the raw header dict."""
    header, data_start, size = read_header(path)
    want = set(names) if names is not None else None
    tensors: Dict[str, np.ndarray] = {}
    with open(path, "rb") as fh:
        fh.seek(data_start)
        payload = fh.read()
    if len(payload) != size - data_start:
        raise ValueError("safetensors payload truncated")
    for name, rec in header.items():
        if name == "__metadata__":
            continue
        if want is not None and name not in want:
            continue
        dtype = rec["dtype"]
        shape = rec["shape"]
        start, end = rec["data_offsets"]
        raw = payload[start:end]
        if dtype == "BF16":
            arr = bf16_bytes_to_f32(raw)
        elif dtype in _DTYPE_TO_NUMPY:
            arr = np.frombuffer(raw, dtype=_DTYPE_TO_NUMPY[dtype]).copy()
        else:
            raise ValueError(f"unsupported safetensors dtype {dtype}")
        expected = int(np.prod(shape)) if len(shape) else 0
        if arr.size != expected:
            raise ValueError(f"tensor {name}: element count mismatch")
        tensors[name] = arr.reshape(shape)
    return tensors, header


def validate_offsets(header: dict, file_size: int, data_start: int) -> List[str]:
    """Structural checks the C++ runtime mirrors; returns problem strings."""
    problems: List[str] = []
    span = file_size - data_start
    for name, rec in header.items():
        if name == "__metadata__":
            continue
        if set(rec.keys()) < {"dtype", "shape", "data_offsets"}:
            problems.append(f"tensor {name}: incomplete header record")
            continue
        start, end = rec["data_offsets"]
        if not (0 <= start <= end <= span):
            problems.append(f"tensor {name}: data_offsets outside payload")
        expect = 1
        for dim in rec["shape"]:
            expect *= int(dim)
        nbytes = end - start
        per = _DTYPE_SIZES.get(rec["dtype"])
        if per is None:
            problems.append(f"tensor {name}: unsupported dtype {rec['dtype']}")
        elif nbytes != expect * per:
            problems.append(f"tensor {name}: byte span does not match shape")
    return problems
