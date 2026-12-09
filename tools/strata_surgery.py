#!/usr/bin/env python3
"""Strata-MoE surgery: cut donor FFN slices and write a strata pack.

A pack is one safetensors file holding
  expert.{layer}.{group}.key    bf16 [group_size, d_bb]   rows of donor key, first d_bb cols
  expert.{layer}.{group}.value  bf16 [d_bb, group_size]   donor value cols, first d_bb rows
  gate.{layer}.weight           bf16 [experts, d_bb]      least-squares gate rows
plus a `__metadata__` manifest (schema in tools/strata_spec.py) so the C++
runtime can validate everything before allocating.

The donor is read lazily (one FFN pair at a time), so building the pack for
the real 27 GB donor never needs the full checkpoint in memory. Expert
tensors are exact cuts of the donor: slicing plus deterministic grafting
adds zero parameters (see docs/strata-moe.md, section 2).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0] or ".")

import strata_spec as spec
import strata_safetensors as st
from rwkv7_torch import lazy_read_tensor

EXPERT_KEY_FMT = "expert.{layer}.{group}.key"
EXPERT_VALUE_FMT = "expert.{layer}.{group}.value"
GATE_FMT = "gate.{layer}.weight"


class StrataPackError(ValueError):
    pass


def checkpoint_fingerprint(path: str) -> str:
    """Stable fingerprint over (name, dtype, shape) of every tensor."""
    if path.endswith(".safetensors"):
        from rwkv7_torch import safetensors_index
        entries = sorted((m.name, m.dtype, list(m.shape)) for m in safetensors_index(path).values())
    else:
        from rwkv7_torch import pth_tensor_index
        entries = sorted((m.name, m.dtype, list(m.shape)) for m in pth_tensor_index(path).values())
    blob = json.dumps(entries, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(blob).hexdigest()


def expert_tensor_count(donor_layers: int, experts: int) -> int:
    return donor_layers * experts * 2 + donor_layers


def build_pack(
    backbone_path: str,
    donor_path: str,
    experts: int,
    output: str,
    group_sizes: Optional[Sequence[int]] = None,
    gates: Optional[Dict[int, np.ndarray]] = None,
    calibrated: bool = False,
    backbone_spec: Optional[spec.ModelSpec] = None,
    donor_spec: Optional[spec.ModelSpec] = None,
) -> dict:
    """Cut slices from the donor and write the pack; returns the manifest.

    `backbone_spec` / `donor_spec` default to the real g1m pair; tests pass
    scaled-down geometries with the same tensor inventory.
    """
    if group_sizes is None:
        group_sizes = spec.deterministic_groups(spec.RWKV7_G1M_13_3B.f, experts)
    if len(group_sizes) != experts:
        raise StrataPackError("group_sizes length must equal --experts")
    bounds = spec.group_bounds(group_sizes)

    bb = backbone_spec or spec.RWKV7_G1M_1_5B
    ex = donor_spec or spec.RWKV7_G1M_13_3B
    manifest = spec.build_manifest(bb, ex, experts, list(group_sizes), calibrated)
    manifest["fingerprint"] = {
        "backbone": checkpoint_fingerprint(backbone_path),
        "donor": checkpoint_fingerprint(donor_path),
    }

    d_bb, f_ex, d_ex = bb.d, ex.f, ex.d
    if f_ex != sum(group_sizes):
        raise StrataPackError("group sizes must sum to the donor f axis")

    # Validate donor geometry lazily from the index only (cheap).
    donor_meta = _checkpoint_meta(donor_path)
    key0 = donor_meta.get("blocks.0.ffn.key.weight")
    val0 = donor_meta.get("blocks.0.ffn.value.weight")
    if key0 is None or val0 is None:
        raise StrataPackError("donor checkpoint lacks blocks.0.ffn.{key,value}.weight")
    if key0 != [f_ex, d_ex] or val0 != [d_ex, f_ex]:
        raise StrataPackError(
            f"donor FFN shapes {key0}/{val0} do not match the spec "
            f"([f={f_ex}, d={d_ex}] / [d={d_ex}, f={f_ex}])"
        )

    tensors = _stream_pack(backbone_path, donor_path, manifest, bounds, gates, bb, ex)
    st.save(output, tensors, metadata=manifest, bf16_names=sorted(tensors.keys()))
    return manifest


def _checkpoint_meta(path: str) -> Dict[str, list]:
    if path.endswith(".safetensors"):
        from rwkv7_torch import safetensors_index
        return {m.name: list(m.shape) for m in safetensors_index(path).values()}
    from rwkv7_torch import pth_tensor_index
    return {m.name: list(m.shape) for m in pth_tensor_index(path).values()}


def _stream_pack(
    backbone_path: str,
    donor_path: str,
    manifest: dict,
    bounds: Sequence[int],
    gates: Optional[Dict[int, np.ndarray]],
    bb: spec.ModelSpec,
    ex: spec.ModelSpec,
) -> Dict[str, np.ndarray]:
    """Materialize pack tensors (dict form; strata_safetensors saves bf16)."""
    d_bb, d_ex = bb.d, ex.d
    tensors: Dict[str, np.ndarray] = {}
    for ell in range(ex.layers):
        key_full = lazy_read_tensor(donor_path, f"blocks.{ell}.ffn.key.weight")
        val_full = lazy_read_tensor(donor_path, f"blocks.{ell}.ffn.value.weight")
        for g in range(manifest["experts"]):
            rows = slice(bounds[g], bounds[g + 1])
            tensors[EXPERT_KEY_FMT.format(layer=ell, group=g)] = (
                np.ascontiguousarray(key_full[rows, :d_bb]).astype(np.float32))
            tensors[EXPERT_VALUE_FMT.format(layer=ell, group=g)] = (
                np.ascontiguousarray(val_full[:d_bb, rows]).astype(np.float32))
        gate = None if gates is None else gates.get(ell)
        if gate is None:
            gate = np.zeros((manifest["experts"], d_bb), dtype=np.float32)
        tensors[GATE_FMT.format(layer=ell)] = np.asarray(gate, dtype=np.float32)
    return tensors


def verify_pack(path: str) -> dict:
    """Load a pack, validate the manifest and every tensor shape; returns it."""
    header, data_start, file_size = st.read_header(path)
    metadata = header.get("__metadata__")
    if not metadata:
        raise StrataPackError("pack header lacks __metadata__ manifest")
    manifest = {k: _coerce(v) for k, v in metadata.items()}
    problems = spec.validate_manifest(manifest)
    if problems:
        raise StrataPackError("manifest invalid: " + "; ".join(problems))
    shapes = _checkpoint_meta(path)
    experts = manifest["experts"]
    l_ex = manifest["donor"]["layers"]
    d_bb = manifest["backbone"]["d"]
    sizes = manifest["group_sizes"]
    for ell in range(l_ex):
        for g in range(experts):
            kname = EXPERT_KEY_FMT.format(layer=ell, group=g)
            vname = EXPERT_VALUE_FMT.format(layer=ell, group=g)
            if shapes.get(kname) != [sizes[g], d_bb]:
                raise StrataPackError(f"{kname}: shape {shapes.get(kname)} != [{sizes[g]}, {d_bb}]")
            if shapes.get(vname) != [d_bb, sizes[g]]:
                raise StrataPackError(f"{vname}: shape {shapes.get(vname)} != [{d_bb}, {sizes[g]}]")
        gname = GATE_FMT.format(layer=ell)
        if shapes.get(gname) != [experts, d_bb]:
            raise StrataPackError(f"{gname}: shape {shapes.get(gname)} != [{experts}, {d_bb}]")
    problems = st.validate_offsets(header, file_size, data_start)
    if problems:
        raise StrataPackError("pack offsets invalid: " + "; ".join(problems))
    return manifest


def _coerce(text: str):
    """Manifest values arrive as JSON-encoded strings in __metadata__."""
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return text


class StrataExpertPack:
    """Runtime-side pack: routed residual experts for the reference forward."""

    def __init__(self, path: str) -> None:
        self.manifest = verify_pack(path)
        tensors, _ = st.load(path)
        self.tensors = tensors
        self.experts = self.manifest["experts"]
        self.d_bb = self.manifest["backbone"]["d"]
        self.sizes = self.manifest["group_sizes"]
        self.bounds = spec.group_bounds(self.sizes)
        self.bands = {b["backbone_layer"]: (b["donor_begin"], b["donor_end"])
                      for b in self.manifest["bands"]}

    def residual(self, backbone_layer: int, ln2_out: np.ndarray) -> np.ndarray:
        """Sum of routed expert residuals for every donor layer in the band."""
        if backbone_layer not in self.bands:
            return np.zeros_like(ln2_out)
        begin, end = self.bands[backbone_layer]
        out = np.zeros_like(ln2_out)
        for ell in range(begin, end):
            gate = self.tensors[GATE_FMT.format(layer=ell)]
            scores = ln2_out @ gate.T                      # [T, E]
            picks = np.argmax(scores, axis=1)              # [T]
            for g in np.unique(picks):
                mask = picks == g
                key = self.tensors[EXPERT_KEY_FMT.format(layer=ell, group=int(g))]
                value = self.tensors[EXPERT_VALUE_FMT.format(layer=ell, group=int(g))]
                hid = np.square(np.maximum(ln2_out[mask] @ key.T, 0.0))
                out[mask] += hid @ value.T
        return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a Strata-MoE pack")
    parser.add_argument("--backbone", required=True, help="rwkv7-g1m-1.5b checkpoint (.pth/.safetensors)")
    parser.add_argument("--donor", required=True, help="rwkv7-g1m-13.3b checkpoint (.pth/.safetensors)")
    parser.add_argument("--experts", type=int, default=spec.DEFAULT_EXPERTS)
    parser.add_argument("--groups-json", default=None,
                        help="calibrated group sizes: {'group_sizes': [...], 'gates': {layer: [[...]]}}")
    parser.add_argument("--output", required=True)
    parser.add_argument("--verify-only", default=None, metavar="PACK",
                        help="validate an existing pack and print its budget")
    args = parser.parse_args()
    if args.verify_only:
        manifest = verify_pack(args.verify_only)
        budget = manifest["budget"]
        for key in ("backbone_params", "expert_slice_params", "active_params", "gate_params", "pack_params"):
            print(f"{key} = {budget[key]:,}")
        return
    group_sizes = None
    gates = None
    calibrated = False
    if args.groups_json:
        with open(args.groups_json, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        group_sizes = data.get("group_sizes")
        calibrated = bool(data.get("calibrated"))
        gates = {int(k): np.asarray(v, dtype=np.float32)
                 for k, v in (data.get("gates") or {}).items()}
    manifest = build_pack(args.backbone, args.donor, args.experts, args.output,
                          group_sizes=group_sizes, gates=gates, calibrated=calibrated)
    budget = manifest["budget"]
    print(f"wrote {args.output}")
    print(f"active per token = {budget['active_params']:,}")
    print(f"pack total       = {budget['pack_params']:,}")


if __name__ == "__main__":
    main()
