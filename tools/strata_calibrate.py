#!/usr/bin/env python3
"""Strata-MoE calibration: MoEfication groups + least-squares gates.

Replaces the deterministic contiguous f-axis partition of a pack with
activation-driven groups and fits the per-donor-layer gate tables:

1. run the backbone reference forward over a text corpus, collecting the
   per-layer `ln2` stream (the grafted expert input);
2. for every donor layer, feed the grafted inputs `[x_bb; 0]` to the donor
   key and record per-unit `relu^2` mass (exact for the grafted subspace);
3. k-means the donor units once, on the activation pattern averaged across
   donor layers -> one global group geometry (classic MoEfication
   clustering; the pack schema shares one geometry across layers);
4. fit a linear gate `W_g [E, d_bb]` per donor layer by ridge least squares
   against that layer's per-group masses — a closed-form fit, no weight
   training;
5. re-cut the expert slices for the new groups and write the calibrated pack.

The output pack keeps the manifest schema (with `calibrated: true`), and the
budget formulas use `max(group_sizes)` because calibrated groups are uneven.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0] or ".")

import strata_spec as spec
import strata_surgery as surgery
from rwkv7_torch import RWKV7Reference, WorldTokenizer, lazy_read_tensor, load_state_dict


class CalibrationError(ValueError):
    pass


def kmeans(values: np.ndarray, k: int, iters: int = 15, seed: int = 0) -> np.ndarray:
    """Tiny deterministic k-means (farthest-point init); returns assignments."""
    units = values.shape[0]
    if k <= 0 or k > units:
        raise CalibrationError(f"k={k} outside 1..{units}")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    feats = values / np.maximum(norms, 1e-12)
    # spread-out deterministic seeding (farthest-point style)
    first = int(np.argmax(((feats - feats.mean(axis=0)) ** 2).sum(axis=1)))
    centers = [feats[first]]
    for step in range(1, k):
        stacked = np.asarray(centers)
        d2 = ((feats[:, None, :] - stacked[None, :, :]) ** 2).sum(axis=2).min(axis=1)
        pick = int(np.argmax(d2))
        centers.append(feats[pick])
    centers = np.asarray(centers)
    assign = np.zeros(units, dtype=np.int64)
    for _ in range(iters):
        d2 = ((feats[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new_assign = np.argmin(d2, axis=1)
        if np.array_equal(new_assign, assign):
            break
        assign = new_assign
        for c in range(k):
            members = feats[assign == c]
            if len(members):
                centers[c] = members.mean(axis=0)
    # empty clusters steal one unit from the largest cluster
    counts = np.bincount(assign, minlength=k)
    for c in range(k):
        if counts[c] == 0:
            donor = int(np.argmax(counts))
            move = np.where(assign == donor)[0][-1]
            assign[move] = c
            counts[donor] -= 1
            counts[c] += 1
    return assign


def fit_gate(features: np.ndarray, masses: np.ndarray, ridge: float = 1e-4) -> np.ndarray:
    """Ridge least squares: features [N, d] -> masses [N, E]; returns W [E, d]."""
    if features.shape[0] < features.shape[1]:
        # underdetermined: fall back to minimum-norm solution via lstsq
        coef, _, _, _ = np.linalg.lstsq(features, masses, rcond=None)
        return np.ascontiguousarray(coef.T)
    gram = features.T @ features + ridge * np.eye(features.shape[1], dtype=features.dtype)
    rhs = features.T @ masses
    coef = np.linalg.solve(gram, rhs)
    return np.ascontiguousarray(coef.T)


def _graft_input(streams, host_of, ell):
    """Backbone ln2 stream of the band host (transport-safe form)."""
    sel = host_of[ell]
    return streams[sel]


def calibrate_pack(
    pack_path: str,
    backbone_path: str,
    donor_path: str,
    corpus: Sequence[str],
    output: str,
    clusters: int = 0,
    max_tokens: int = 4096,
    ridge: float = 1e-4,
    vocab_path: str = None,
) -> dict:
    manifest = surgery.verify_pack(pack_path)
    experts = int(manifest["experts"])
    if clusters:
        experts = clusters
    d_bb = int(manifest["backbone"]["d"])
    l_bb = int(manifest["backbone"]["layers"])
    l_ex = int(manifest["donor"]["layers"])

    backbone_sd = load_state_dict(backbone_path)
    reference = RWKV7Reference(backbone_sd)
    tokenizer = WorldTokenizer(vocab_path)
    vocab = int(backbone_sd["emb.weight"].shape[0])
    tokens: List[int] = []
    for text in corpus:
        tokens.extend(tokenizer.encode(text))
    tokens = [t for t in tokens if 0 <= t < vocab]
    tokens = tokens[:max_tokens]
    if len(tokens) < 8:
        raise CalibrationError("corpus too small after encoding (need >= 8 tokens)")

    _, ln2 = reference.forward(tokens, collect_ln2=True)
    streams = dict(ln2)

    donor_meta = surgery._checkpoint_meta(donor_path)
    f_ex = int(donor_meta["blocks.0.ffn.key.weight"][0])
    d_ex = int(donor_meta["blocks.0.ffn.key.weight"][1])

    host_of = [spec.band_host(ell, l_bb, l_ex) for ell in range(l_ex)]

    # Cluster once on the donor-layer-averaged unit response pattern:
    # pattern[u, :] = mean over layers and tokens of act[t, u] * x[t]  — each
    # unit's linear response to the grafted stream, a compact co-activation
    # feature for MoEfication-style clustering.
    pattern = np.zeros((f_ex, d_bb), dtype=np.float64)
    for ell in range(l_ex):
        feats_in = _graft_input(streams, host_of, ell)
        padded = np.concatenate([feats_in, np.zeros((feats_in.shape[0], d_ex - d_bb),
                                                    dtype=feats_in.dtype)], axis=1)
        key = lazy_read_tensor(donor_path, f"blocks.{ell}.ffn.key.weight")
        act = np.square(np.maximum(padded @ key.T, 0.0))          # [T, f_ex]
        pattern += act.T @ feats_in / max(feats_in.shape[0], 1)
    pattern /= max(l_ex, 1)
    assign = kmeans(pattern, experts)
    counts = np.bincount(assign, minlength=experts)
    group_sizes = [int(c) for c in counts]
    bounds = spec.group_bounds(group_sizes)

    gates: Dict[int, np.ndarray] = {}
    for ell in range(l_ex):
        feats_in = _graft_input(streams, host_of, ell)
        padded = np.concatenate([feats_in, np.zeros((feats_in.shape[0], d_ex - d_bb),
                                                    dtype=feats_in.dtype)], axis=1)
        key = lazy_read_tensor(donor_path, f"blocks.{ell}.ffn.key.weight")
        act = np.square(np.maximum(padded @ key.T, 0.0))
        masses = np.stack([act[:, bounds[g]:bounds[g + 1]].sum(axis=1)
                           for g in range(experts)], axis=1)       # [T, E]
        gates[ell] = fit_gate(feats_in, masses, ridge=ridge)

    manifest = surgery.build_pack(
        backbone_path, donor_path, experts, output,
        group_sizes=group_sizes, gates=gates, calibrated=True,
        backbone_spec=_spec_from_manifest(manifest["backbone"], "backbone"),
        donor_spec=_spec_from_manifest(manifest["donor"], "donor"),
    )
    with open(output + ".groups.json", "w", encoding="utf-8") as fh:
        json.dump({"group_sizes": group_sizes, "calibrated": True,
                   "gates": {str(ell): gates[ell].tolist() for ell in range(l_ex)}}, fh)
    return manifest


def _spec_from_manifest(section: dict, which: str) -> spec.ModelSpec:
    return spec.ModelSpec(
        name=str(section.get("name", which)),
        d=int(section["d"]),
        layers=int(section["layers"]),
        f=int(section["f"]),
        heads=int(section["heads"]),
        vocab=int(section["vocab"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate a Strata-MoE pack (MoEfication)")
    parser.add_argument("--pack", required=True, help="existing (deterministic) pack")
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--donor", required=True)
    parser.add_argument("--corpus", required=True, help="plain-text corpus file")
    parser.add_argument("--output", required=True)
    parser.add_argument("--clusters", type=int, default=0, help="override expert count")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--vocab", default=None, help="world vocab file (optional)")
    args = parser.parse_args()
    with open(args.corpus, "r", encoding="utf-8") as fh:
        corpus = fh.read()
    manifest = calibrate_pack(args.pack, args.backbone, args.donor, [corpus],
                              args.output, clusters=args.clusters,
                              max_tokens=args.max_tokens, ridge=args.ridge,
                              vocab_path=args.vocab)
    budget = manifest["budget"]
    print(f"wrote {args.output} (calibrated)")
    print(f"group sizes = {manifest['group_sizes']}")
    print(f"active per token (worst case) = {budget['active_params']:,}")


if __name__ == "__main__":
    main()
