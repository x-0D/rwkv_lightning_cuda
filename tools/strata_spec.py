#!/usr/bin/env python3
"""Strata-MoE spec: the single source of truth for graft geometry and budgets.

Strata-MoE turns a dense RWKV-7 backbone (`rwkv7-g1m-1.5b`) into a residual
MoE by grafting feed-forward slices cut from a wider donor (`rwkv7-g1m-13.3b`).

Design invariants (all of them are proved in `lean/Strata/Slices.lean`):

* **Residual slice experts.** A donor FFN is `value(relu^2(key(x)))`; the f
  axis is a pure contraction, so
      value(relu^2(key(x))) = sum_e value[:, G_e](relu^2(key[G_e, :](x)))
  for any partition {G_e} of the f axis.  Each group is an exact residual
  expert of the donor FFN.
* **Deterministic subspace grafting.** The backbone hidden width `d_bb` is
  embedded into the donor width `d_ex` with `[I; 0]` (identity then zeros) and
  the donor output is projected back by truncation (first `d_bb` rows).  Both
  maps are constants, so a grafted expert stores *truncated* tensors
  `key[G_e, :d_bb]` and `value[:d_bb, G_e]` and evaluates
      y = value[:d_bb, G_e] @ relu^2(key[G_e, :d_bb] @ x_bb)
  exactly, with **zero extra parameters**.
* **Depth bands.** Donor layer `l` (0-based, `L_ex` layers) is hosted by
  backbone layer `band_host(l)`, where the bands partition
  `[0, L_ex)` into `L_bb` contiguous bands:
      band_bound(l) = l * L_ex // L_bb      (for l = 0 .. L_bb)
  Each token activates exactly one expert per donor layer, so the active
  budget counts one slice per donor layer.
* **MoEfication routing.** Groups are either the deterministic contiguous
  partition of f (default) or k-means clusters of donor FFN activations
  (`tools/strata_calibrate.py`).  A per-donor-layer linear gate (fitted by
  least squares, no weight training) scores each group; the runtime takes the
  argmax.  Group sizes may be uneven after calibration, so every budget below
  is stated with `max(group_sizes)` (worst case).

Tensor inventory: the ledger below enumerates exactly the tensors the engine
loads (`cuda/modeling_rwkv7/weights/load.cu`, `for_each_layer_source_tensor`);
low-rank rank follows the fixture convention `R = d / 16`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    """Dense g1m model geometry (matches the engine loader inventory)."""

    name: str
    d: int          # channels (n_embd)
    layers: int     # blocks
    f: int          # ffn width (ffn.key/value contraction axis)
    heads: int      # attention heads (head_size = 64)
    vocab: int      # world tokenizer rows (emb/head)

    @property
    def rank(self) -> int:
        """att.w1/w2, a1/a2, g1/g2, v1/v2 low-rank width (d / 16)."""
        return self.d // 16


RWKV7_G1M_1_5B = ModelSpec(
    name="rwkv7-g1m-1.5b", d=2048, layers=24, f=8192, heads=32, vocab=65536
)
RWKV7_G1M_13_3B = ModelSpec(
    name="rwkv7-g1m-13.3b", d=4096, layers=61, f=16384, heads=64, vocab=65536
)

HEAD_SIZE = 64  # engine constant (kernels hard-code 64 channels per head)


# ---------------------------------------------------------------------------
# Parameter ledger: dense g1m (tensor names == engine loader)
# ---------------------------------------------------------------------------


def dense_layer_params(m: ModelSpec, layer: int) -> int:
    """Parameters of one dense block, tensor-for-tensor with the loader.

    ln0 exists on layer 0 only; att.v0/v1/v2 exist on layers > 0 only.
    Every other tensor below is required by `for_each_layer_source_tensor`.
    """
    d, f, R = m.d, m.f, m.rank
    total = 0
    # ln1 / ln2 (weight + bias)
    total += 2 * d + 2 * d
    if layer == 0:
        total += 2 * d  # ln0.weight + ln0.bias
    # att.x_r/w/k/v/a/g: per-channel token-shift vectors
    total += 6 * d
    # att.receptance/key/value/output.weight: full C2C
    total += 4 * d * d
    # att.w0 (vector) + att.w1/w2 (rank R)
    total += d + 2 * d * R
    # att.a0 (vector) + att.a1/a2 (rank R)
    total += d + 2 * d * R
    # att.g1/g2 (rank R, no g0)
    total += 2 * d * R
    # att.k_k, att.k_a, att.r_k (heads x head_size each, = d total)
    total += 3 * d
    # att.ln_x.weight + att.ln_x.bias
    total += 2 * d
    if layer > 0:
        # att.v0 + att.v1/v2 (rank R)
        total += d + 2 * d * R
    # ffn.x_k (vector) + ffn.key/value (2 * d * f)
    total += d + 2 * d * f
    return total


def dense_global_params(m: ModelSpec) -> int:
    """emb.weight + ln_out.weight/bias + head.weight."""
    return m.vocab * m.d + 2 * m.d + m.vocab * m.d


def dense_params(m: ModelSpec) -> int:
    """Full dense checkpoint size."""
    per_layer0 = dense_layer_params(m, 0)
    per_layer_n = dense_layer_params(m, 1)
    return per_layer0 + (m.layers - 1) * per_layer_n + dense_global_params(m)


# ---------------------------------------------------------------------------
# Backbone ledger (what stays active every token)
# ---------------------------------------------------------------------------


def backbone_params(m: ModelSpec = RWKV7_G1M_1_5B) -> int:
    """Active backbone ledger = dense ledger (the whole 1.5b stays resident)."""
    return dense_params(m)


# ---------------------------------------------------------------------------
# Graft geometry
# ---------------------------------------------------------------------------


def band_bound(l: int, l_bb: int, l_ex: int) -> int:
    """Depth-band boundary: backbone layer band l spans [bound(l), bound(l+1))."""
    return l * l_ex // l_bb


def band_of(l: int, l_bb: int, l_ex: int) -> Tuple[int, int]:
    """Donor-layer band hosting: [band_bound(l), band_bound(l+1))."""
    return band_bound(l, l_bb, l_ex), band_bound(l + 1, l_bb, l_ex)


def band_host(ell: int, l_bb: int, l_ex: int) -> int:
    """Backbone layer that hosts donor layer ell (inverse of band_of)."""
    if ell < 0 or ell >= l_ex:
        raise ValueError("donor layer out of range")
    lo, hi = 0, l_bb
    while lo < hi:  # bands are disjoint and monotone; bisect
        mid = (lo + hi) // 2
        if band_bound(mid + 1, l_bb, l_ex) <= ell:
            lo = mid + 1
        else:
            hi = mid
    return lo


def band_sizes(l_bb: int, l_ex: int) -> List[int]:
    return [
        band_bound(l + 1, l_bb, l_ex) - band_bound(l, l_bb, l_ex)
        for l in range(l_bb)
    ]


def deterministic_groups(f: int, experts: int) -> List[int]:
    """Contiguous equal partition of the f axis into `experts` groups."""
    if f % experts != 0:
        raise ValueError("deterministic groups require f % experts == 0")
    return [f // experts] * experts


def group_bounds(sizes: Sequence[int]) -> List[int]:
    bounds = [0]
    for s in sizes:
        bounds.append(bounds[-1] + s)
    return bounds


def expert_slice_params(
    d_bb: int, f_ex: int, group_size: int
) -> int:
    """Truncated slice tensors for one (donor layer, group) expert.

    key' = key[G, :d_bb]  (group_size x d_bb)
    value' = value[:d_bb, G]  (d_bb x group_size)
    """
    return group_size * d_bb + d_bb * group_size


def active_expert_params(
    d_bb: int, f_ex: int, l_ex: int, group_sizes: Sequence[int]
) -> int:
    """Per-token active expert ledger: one slice per donor layer, worst case."""
    return l_ex * expert_slice_params(d_bb, f_ex, max(group_sizes))


def gate_params(l_ex: int, experts: int, d_bb: int) -> int:
    """Least-squares linear gates: one [experts x d_bb] table per donor layer."""
    return l_ex * experts * d_bb


def pack_params(
    backbone: ModelSpec,
    donor: ModelSpec,
    experts: int,
    group_sizes: Sequence[int],
) -> int:
    """Pack ledger: backbone + full donor (retained for re-slicing / latent
    replay) + gate tables.  Expert slices are cut from the donor, so storing
    the donor covers them; the engine mmaps slices through the manifest."""
    return (
        dense_params(backbone)
        + dense_params(donor)
        + gate_params(donor.layers, experts, backbone.d)
    )


def active_params(
    backbone: ModelSpec,
    donor: ModelSpec,
    experts: int,
    group_sizes: Sequence[int],
) -> int:
    """Per-token active ledger: backbone + one expert slice per donor layer.

    Router tables (gates) are excluded from the activation budget and reported
    separately by `gate_params`.
    """
    return backbone_params(backbone) + active_expert_params(
        backbone.d, donor.f, donor.layers, group_sizes
    )


# ---------------------------------------------------------------------------
# Pack manifest schema (shared by tools and the C++ runtime)
# ---------------------------------------------------------------------------

STRATA_MANIFEST_VERSION = 1
STRATA_PACK_MAGIC = "strata-pack"
DEFAULT_EXPERTS = 16


def build_manifest(
    backbone: ModelSpec = RWKV7_G1M_1_5B,
    donor: ModelSpec = RWKV7_G1M_13_3B,
    experts: int = DEFAULT_EXPERTS,
    group_sizes: Sequence[int] | None = None,
    calibrated: bool = False,
) -> dict:
    """Manifest describing the pack; the runtime validates every field."""
    if group_sizes is None:
        group_sizes = deterministic_groups(donor.f, experts)
    if sum(group_sizes) != donor.f or len(group_sizes) != experts:
        raise ValueError("group sizes must partition the donor f axis")
    bb, ex = backbone.d, donor.d
    bounds = group_bounds(group_sizes)
    bands = [band_of(l, backbone.layers, donor.layers) for l in range(backbone.layers)]
    return {
        "magic": STRATA_PACK_MAGIC,
        "version": STRATA_MANIFEST_VERSION,
        "backbone": {
            "name": backbone.name,
            "d": bb,
            "layers": backbone.layers,
            "f": backbone.f,
            "heads": backbone.heads,
            "vocab": backbone.vocab,
        },
        "donor": {
            "name": donor.name,
            "d": ex,
            "layers": donor.layers,
            "f": donor.f,
            "heads": donor.heads,
            "vocab": donor.vocab,
        },
        "experts": experts,
        "calibrated": calibrated,
        "group_sizes": list(group_sizes),
        "group_bounds": bounds,
        "bands": [
            {"backbone_layer": l, "donor_begin": lo, "donor_end": hi}
            for l, (lo, hi) in enumerate(bands)
        ],
        "graft": {
            "embed": "identity_zero_pad",
            "extract": "truncate_first_d_bb",
            "extra_params": 0,
        },
        "budget": {
            "backbone_params": backbone_params(backbone),
            "expert_slice_params": active_expert_params(
                bb, donor.f, donor.layers, group_sizes
            ),
            "active_params": active_params(backbone, donor, experts, group_sizes),
            "gate_params": gate_params(donor.layers, experts, bb),
            "pack_params": pack_params(backbone, donor, experts, group_sizes),
        },
        "tensors": {
            # name pattern documented here; strata_surgery.py fills real offsets
            "expert": "expert.{layer}.{group}.key / .value",
            "gate": "gate.{layer}.weight",
        },
    }


def validate_manifest(manifest: dict) -> List[str]:
    """Structural validation shared by tools and the C++ runtime.

    Returns a list of problems; empty means the manifest is consistent.
    """
    problems: List[str] = []
    if manifest.get("magic") != STRATA_PACK_MAGIC:
        problems.append("bad magic")
    if manifest.get("version") != STRATA_MANIFEST_VERSION:
        problems.append("unsupported manifest version")
    bb_spec = manifest.get("backbone", {})
    ex_spec = manifest.get("donor", {})
    bb, ex = bb_spec.get("d"), ex_spec.get("d")
    if not (isinstance(bb, int) and 0 < bb <= ex):
        problems.append("backbone width must be positive and <= donor width")
    l_bb, l_ex = bb_spec.get("layers"), ex_spec.get("layers")
    f_ex = ex_spec.get("f")
    experts = manifest.get("experts")
    sizes = manifest.get("group_sizes")
    if not (isinstance(experts, int) and experts > 0):
        problems.append("experts must be positive")
    if not isinstance(sizes, list) or not sizes:
        problems.append("group_sizes missing")
    else:
        if len(sizes) != experts:
            problems.append("group_sizes length != experts")
        if sum(sizes) != f_ex:
            problems.append("group_sizes do not partition donor f")
        if any((not isinstance(s, int)) or s <= 0 for s in sizes):
            problems.append("group sizes must be positive integers")
    if not (isinstance(l_bb, int) and isinstance(l_ex, int) and 0 < l_bb <= l_ex):
        problems.append("band count must be positive and <= donor layers")
    else:
        bounds = [band_bound(l, l_bb, l_ex) for l in range(l_bb + 1)]
        if bounds[0] != 0 or bounds[-1] != l_ex:
            problems.append("bands must cover [0, donor layers)")
        if any(b <= a for a, b in zip(bounds, bounds[1:])):
            problems.append("bands must be increasing")
        bands = manifest.get("bands")
        if not isinstance(bands, list) or len(bands) != l_bb:
            problems.append("bands table missing or wrong length")
        else:
            for l, entry in enumerate(bands):
                if entry.get("backbone_layer") != l:
                    problems.append(f"band {l}: backbone_layer mismatch")
                if entry.get("donor_begin") != bounds[l]:
                    problems.append(f"band {l}: donor_begin mismatch")
                if entry.get("donor_end") != bounds[l + 1]:
                    problems.append(f"band {l}: donor_end mismatch")
    graft = manifest.get("graft", {})
    if graft.get("embed") != "identity_zero_pad":
        problems.append("graft.embed must be identity_zero_pad")
    if graft.get("extract") != "truncate_first_d_bb":
        problems.append("graft.extract must be truncate_first_d_bb")
    if graft.get("extra_params") != 0:
        problems.append("grafting must add zero parameters")
    budget = manifest.get("budget", {})
    if isinstance(experts, int) and isinstance(sizes, list) and sizes:
        expected_slice = active_expert_params(bb, f_ex, l_ex, sizes)
        if budget.get("expert_slice_params") != expected_slice:
            problems.append("budget.expert_slice_params mismatch")
        expected_active = expected_slice + dense_params(
            ModelSpec(**{k: v for k, v in bb_spec.items() if k != "name"}, name=bb_spec.get("name", ""))
        )
        if budget.get("active_params") != expected_active:
            problems.append("budget.active_params mismatch")
    return problems


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Strata-MoE pack spec")
    parser.add_argument("--experts", type=int, default=16)
    parser.add_argument("--json", action="store_true", help="print manifest JSON")
    args = parser.parse_args()
    bb, ex = RWKV7_G1M_1_5B, RWKV7_G1M_13_3B
    sizes = deterministic_groups(ex.f, args.experts)
    manifest = build_manifest(bb, ex, args.experts, sizes)
    if args.json:
        print(json.dumps(manifest, indent=2))
        return
    print(f"backbone {bb.name}: dense = {dense_params(bb):,}")
    print(f"donor   {ex.name}: dense = {dense_params(ex):,}")
    print(f"experts = {args.experts}, group size = {sizes[0]:,}")
    print(f"expert slice (active)  = {manifest['budget']['expert_slice_params']:,}")
    print(f"active per token       = {manifest['budget']['active_params']:,}")
    print(f"gate tables            = {manifest['budget']['gate_params']:,}")
    print(f"pack total             = {manifest['budget']['pack_params']:,}")
    for l, (lo, hi) in enumerate(
        [band_of(l, bb.layers, ex.layers) for l in range(bb.layers)]
    ):
        if hi - lo > 2:
            print(f"  band {l:2d} hosts donor layers [{lo}, {hi})")


if __name__ == "__main__":
    main()
