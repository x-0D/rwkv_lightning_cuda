#!/usr/bin/env python3
"""Strata-MoE surgery test suite (synthetic checkpoints only).

Runs under `python3 -m unittest discover -s tools/ci -p 'test_*.py'` (the
repo's CI entry point) and also standalone. Everything uses scaled-down
geometries with the exact engine tensor inventory; the real 27 GB donor is
never needed.
"""

import json
import os
import sys
import tempfile
import unittest

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_TOOLS = os.path.abspath(os.path.join(_HERE, os.pardir))
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import strata_spec as spec
import strata_safetensors as st
import strata_surgery as surgery
import strata_calibrate as calib
from rwkv7_torch import (RWKV7Reference, WorldTokenizer, infer_dims,
                         lazy_read_tensor, load_state_dict)

BB = spec.RWKV7_G1M_1_5B
EX = spec.RWKV7_G1M_13_3B

# scaled-down geometries (same tensor inventory, rank conventions)
MINI_BB = spec.ModelSpec(name="mini-bb", d=64, layers=4, f=128, heads=1, vocab=96)
MINI_EX = spec.ModelSpec(name="mini-ex", d=96, layers=10, f=192, heads=1, vocab=96)


def build_mini_model(d, f, layers, vocab, rank, seed):
    rng = np.random.default_rng(seed)
    sd = {
        "emb.weight": rng.normal(0, 0.02, (vocab, d)).astype(np.float32),
        "ln_out.weight": np.ones(d, np.float32),
        "ln_out.bias": np.zeros(d, np.float32),
        "head.weight": rng.normal(0, 0.02, (vocab, d)).astype(np.float32),
    }
    for layer in range(layers):
        prefix = f"blocks.{layer}."
        for name in ("ln0.weight", "ln1.weight", "ln2.weight", "att.ln_x.weight"):
            sd[prefix + name] = np.ones(d, np.float32)
        for name in ("ln0.bias", "ln1.bias", "ln2.bias", "att.x_r", "att.x_w",
                     "att.x_k", "att.x_v", "att.x_a", "att.x_g", "att.w0",
                     "att.a0", "att.k_k", "att.k_a", "att.ln_x.bias", "ffn.x_k"):
            sd[prefix + name] = rng.normal(0, 0.3, d).astype(np.float32)
        for name in ("att.receptance.weight", "att.key.weight",
                     "att.value.weight", "att.output.weight"):
            sd[prefix + name] = (rng.normal(0, 0.05, (d, d)) / np.sqrt(d)).astype(np.float32)
        for lo, hi in (("att.w1", "att.w2"), ("att.a1", "att.a2"),
                       ("att.g1", "att.g2"), ("att.v1", "att.v2")):
            sd[prefix + lo] = rng.normal(0, 0.3, (d, rank)).astype(np.float32)
            sd[prefix + hi] = rng.normal(0, 0.3, (rank, d)).astype(np.float32)
        sd[prefix + "att.r_k"] = rng.normal(0, 0.5, (d // 64, 64)).astype(np.float32)
        sd[prefix + "ffn.key.weight"] = rng.normal(0, 0.1, (f, d)).astype(np.float32)
        sd[prefix + "ffn.value.weight"] = rng.normal(0, 0.1, (d, f)).astype(np.float32)
        if layer > 0:
            sd[prefix + "att.v0"] = rng.normal(0, 0.5, d).astype(np.float32)
            sd[prefix + "att.v1"] = rng.normal(0, 0.3, (d, rank)).astype(np.float32)
            sd[prefix + "att.v2"] = rng.normal(0, 0.3, (rank, d)).astype(np.float32)
    return sd


def bf16_widen(arr):
    raw = st.f32_to_bf16_bytes(np.asarray(arr, dtype=np.float32))
    return st.bf16_bytes_to_f32(raw).reshape(np.shape(arr))


class StrataMiniFixtures(unittest.TestCase):
    """Shared mini checkpoints/pack for the runtime-level tests."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.bb_path = os.path.join(cls.tmp.name, "mini_bb.safetensors")
        cls.ex_path = os.path.join(cls.tmp.name, "mini_ex.safetensors")
        cls.pack_path = os.path.join(cls.tmp.name, "mini_pack.safetensors")
        cls.bb_sd = build_mini_model(MINI_BB.d, MINI_BB.f, MINI_BB.layers,
                                     MINI_BB.vocab, 4, seed=11)
        cls.ex_sd = build_mini_model(MINI_EX.d, MINI_EX.f, MINI_EX.layers,
                                     MINI_EX.vocab, 6, seed=12)
        st.save(cls.bb_path, cls.bb_sd)
        st.save(cls.ex_path, cls.ex_sd)
        cls.experts = 8
        cls.group_sizes = spec.deterministic_groups(MINI_EX.f, cls.experts)
        cls.manifest = surgery.build_pack(
            cls.bb_path, cls.ex_path, cls.experts, cls.pack_path,
            group_sizes=cls.group_sizes,
            backbone_spec=MINI_BB, donor_spec=MINI_EX)
        cls.pack = surgery.StrataExpertPack(cls.pack_path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()


class LedgerTests(unittest.TestCase):
    def test_01_backbone_dense_ledger(self):
        self.assertEqual(spec.dense_params(BB), 1_527_142_400)
        self.assertEqual(spec.backbone_params(BB), 1_527_142_400)

    def test_02_donor_dense_ledger(self):
        self.assertEqual(spec.dense_params(EX), 13_332_160_512)

    def test_03_expert_slice_params(self):
        sizes = spec.deterministic_groups(EX.f, 16)
        self.assertEqual(spec.expert_slice_params(BB.d, EX.f, sizes[0]), 4_194_304)
        self.assertEqual(spec.active_expert_params(BB.d, EX.f, EX.layers, sizes),
                         255_852_544)
        # E-parametric form: the budget scales like L_ex * 2 * d_bb * max(group)
        for e in (8, 16, 32):
            s = spec.deterministic_groups(EX.f, e)
            self.assertEqual(spec.active_expert_params(BB.d, EX.f, EX.layers, s),
                             EX.layers * 2 * BB.d * (EX.f // e))

    def test_04_active_and_pack_budgets(self):
        sizes = spec.deterministic_groups(EX.f, 16)
        self.assertEqual(spec.active_params(BB, EX, 16, sizes), 1_782_994_944)
        self.assertEqual(spec.gate_params(EX.layers, 16, BB.d), 1_998_848)
        self.assertEqual(spec.pack_params(BB, EX, 16, sizes), 14_861_301_760)
        # calibrated uneven groups: budget follows max(group_sizes)
        uneven = [1] * 15 + [EX.f - 15]
        self.assertEqual(
            spec.active_expert_params(BB.d, EX.f, EX.layers, uneven),
            EX.layers * 2 * BB.d * max(uneven))

    def test_05_band_geometry(self):
        bounds = [spec.band_bound(l, BB.layers, EX.layers) for l in range(BB.layers + 1)]
        self.assertEqual(bounds[0], 0)
        self.assertEqual(bounds[-1], EX.layers)
        sizes = [bounds[i + 1] - bounds[i] for i in range(BB.layers)]
        self.assertEqual(sum(sizes), EX.layers)
        self.assertTrue(all(s in (2, 3) for s in sizes))
        self.assertTrue(all(b < a for b, a in zip(bounds, bounds[1:])))
        for ell in range(EX.layers):
            lo, hi = spec.band_of(spec.band_host(ell, BB.layers, EX.layers), BB.layers, EX.layers)
            self.assertTrue(lo <= ell < hi)
        hosts = [spec.band_host(ell, BB.layers, EX.layers) for ell in range(EX.layers)]
        self.assertEqual(hosts, sorted(hosts))

    def test_06_group_partition(self):
        sizes = spec.deterministic_groups(EX.f, 16)
        self.assertEqual(len(sizes), 16)
        self.assertEqual(sum(sizes), EX.f)
        bounds = spec.group_bounds(sizes)
        self.assertEqual(bounds[0], 0)
        self.assertEqual(bounds[-1], EX.f)
        with self.assertRaises(ValueError):
            spec.deterministic_groups(EX.f + 1, 16)

    def test_07_manifest_valid_and_json_stable(self):
        manifest = spec.build_manifest()
        self.assertEqual(spec.validate_manifest(manifest), [])
        blob = json.dumps(manifest)
        self.assertEqual(spec.validate_manifest(json.loads(blob)), [])

    def test_08_manifest_rejects_mutations(self):
        base = spec.build_manifest()
        cases = []
        m = dict(base); m["magic"] = "not-strata"; cases.append(("bad magic", m))
        m = dict(base); m["version"] = 99; cases.append(("version", m))
        m = json.loads(json.dumps(base)); m["group_sizes"][0] += 1
        cases.append(("partition", m))
        m = json.loads(json.dumps(base)); m["bands"] = []
        cases.append(("bands table", m))
        m = json.loads(json.dumps(base)); m["bands"][3]["donor_begin"] += 1
        cases.append(("band entry", m))
        m = json.loads(json.dumps(base)); m["graft"]["extra_params"] = 5
        cases.append(("extra params", m))
        m = json.loads(json.dumps(base)); m["budget"]["active_params"] += 1
        cases.append(("budget", m))
        for expect, m in cases:
            problems = spec.validate_manifest(m)
            self.assertTrue(problems, f"mutation should fail: {expect}")
            token = {"extra params": "zero parameters"}.get(expect, expect.split()[0])
            self.assertTrue(any(token in p for p in problems),
                            f"{expect}: {problems}")

    def test_09_mini_state_dict_roundtrip(self):
        path = os.path.join(tempfile.mkdtemp(), "mini.safetensors")
        sd = build_mini_model(MINI_BB.d, MINI_BB.f, MINI_BB.layers,
                              MINI_BB.vocab, 4, seed=13)
        st.save(path, sd)
        loaded = load_state_dict(path)
        self.assertEqual(set(loaded), set(sd))
        np.testing.assert_array_equal(loaded["emb.weight"], sd["emb.weight"])
        dims = infer_dims(loaded)
        self.assertEqual((dims.d, dims.layers, dims.f, dims.vocab),
                         (MINI_BB.d, MINI_BB.layers, MINI_BB.f, MINI_BB.vocab))
        name = "blocks.2.ffn.key.weight"
        np.testing.assert_array_equal(lazy_read_tensor(path, name), sd[name])
        ref = RWKV7Reference(loaded)
        logits, _ = ref.forward([1, 2, 3])
        self.assertEqual(logits.shape, (3, MINI_BB.vocab))
        self.assertTrue(np.isfinite(logits).all())


class PackTests(StrataMiniFixtures):
    def test_10_slice_cut_matches_donor(self):
        bounds = self.pack.bounds
        for ell in (0, 5, 9):
            key_full = lazy_read_tensor(self.ex_path, f"blocks.{ell}.ffn.key.weight")
            val_full = lazy_read_tensor(self.ex_path, f"blocks.{ell}.ffn.value.weight")
            for g in (0, self.experts - 1):
                rows = slice(bounds[g], bounds[g + 1])
                expect_key = bf16_widen(key_full[rows, :MINI_BB.d])
                expect_val = bf16_widen(val_full[:MINI_BB.d, rows])
                got_key = self.pack.tensors[
                    surgery.EXPERT_KEY_FMT.format(layer=ell, group=g)]
                got_val = self.pack.tensors[
                    surgery.EXPERT_VALUE_FMT.format(layer=ell, group=g)]
                np.testing.assert_array_equal(expect_key, got_key)
                np.testing.assert_array_equal(expect_val, got_val)

    def test_11_slice_reconstruction_lossless(self):
        """Sum of f32 group experts == donor FFN on the grafted input (f32)."""
        rng = np.random.default_rng(7)
        x = rng.normal(0, 1, (6, MINI_BB.d)).astype(np.float32)
        padded = np.concatenate([x, np.zeros((6, MINI_EX.d - MINI_BB.d))], axis=1)
        bounds = self.pack.bounds
        for ell in (2, 9):
            key_full = lazy_read_tensor(self.ex_path, f"blocks.{ell}.ffn.key.weight")
            val_full = lazy_read_tensor(self.ex_path, f"blocks.{ell}.ffn.value.weight")
            full = np.square(np.maximum(padded @ key_full.T, 0.0)) @ val_full.T
            partial = np.zeros_like(full)
            for g in range(self.experts):
                rows = slice(bounds[g], bounds[g + 1])
                partial += (np.square(np.maximum(padded @ key_full[rows].T, 0.0))
                            @ val_full[:, rows].T)
            np.testing.assert_allclose(partial, full, rtol=1e-4, atol=1e-4)

    def test_12_graft_equivalence_exact(self):
        """expert([x; 0])[:d_bb] == truncated expert(x), same f32 tensors."""
        rng = np.random.default_rng(8)
        x = rng.normal(0, 1, (5, MINI_BB.d)).astype(np.float32)
        ell, g = 4, 3
        key_full = lazy_read_tensor(self.ex_path, f"blocks.{ell}.ffn.key.weight")
        val_full = lazy_read_tensor(self.ex_path, f"blocks.{ell}.ffn.value.weight")
        bounds = self.pack.bounds
        rows = slice(bounds[g], bounds[g + 1])
        padded = np.concatenate([x, np.zeros((5, MINI_EX.d - MINI_BB.d))], axis=1)
        via_pad = (np.square(np.maximum(padded @ key_full[rows].T, 0.0))
                   @ val_full[:, rows].T)[:, :MINI_BB.d]
        via_trunc = (np.square(np.maximum(x @ key_full[rows, :MINI_BB.d].T, 0.0))
                     @ val_full[:MINI_BB.d, rows].T)
        np.testing.assert_allclose(via_pad, via_trunc, rtol=1e-5, atol=1e-5)

    def test_13_pack_roundtrip_and_budget(self):
        manifest = surgery.verify_pack(self.pack_path)
        self.assertEqual(manifest["magic"], spec.STRATA_PACK_MAGIC)
        self.assertEqual(spec.validate_manifest(manifest), [])
        sizes = manifest["group_sizes"]
        self.assertEqual(sum(sizes), MINI_EX.f)
        self.assertEqual(manifest["budget"]["expert_slice_params"],
                         spec.active_expert_params(MINI_BB.d, MINI_EX.f,
                                                   MINI_EX.layers, sizes))
        # routed residual (zero gates pick group 0) matches manual computation
        rng = np.random.default_rng(9)
        x = rng.normal(0, 1, (5, MINI_BB.d)).astype(np.float32)
        got = self.pack.residual(1, x)
        lo, hi = spec.band_of(1, MINI_BB.layers, MINI_EX.layers)
        manual = np.zeros_like(x)
        for ell in range(lo, hi):
            key = self.pack.tensors[surgery.EXPERT_KEY_FMT.format(layer=ell, group=0)]
            val = self.pack.tensors[surgery.EXPERT_VALUE_FMT.format(layer=ell, group=0)]
            manual += np.square(np.maximum(x @ key.T, 0.0)) @ val.T
        np.testing.assert_allclose(got, manual, rtol=1e-5, atol=1e-5)
        # uneven calibrated groups still round-trip
        uneven = [1] * (self.experts - 1) + [MINI_EX.f - self.experts + 1]
        alt = os.path.join(self.tmp.name, "uneven.safetensors")
        m2 = surgery.build_pack(self.bb_path, self.ex_path, self.experts, alt,
                                group_sizes=uneven, backbone_spec=MINI_BB,
                                donor_spec=MINI_EX)
        self.assertEqual(m2["group_sizes"], uneven)
        self.assertEqual(surgery.verify_pack(alt)["group_sizes"], uneven)

    def test_14_gate_lsq_argmax_optimality(self):
        """Ridge-LSQ gate preserves the mass argmax on separable clusters."""
        rng = np.random.default_rng(10)
        experts = 3
        d = 16
        centers = rng.normal(0, 6, (experts, d)).astype(np.float32)
        feats = np.concatenate([c + rng.normal(0, 0.3, (40, d))
                                for c in centers]).astype(np.float32)
        true_pick = np.repeat(np.arange(experts), 40)
        weights = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        masses = weights[true_pick][:, None] * np.eye(experts, dtype=np.float32)[true_pick]
        gate = calib.fit_gate(feats, masses, ridge=1e-6)
        picks = np.argmax(feats @ gate.T, axis=1)
        self.assertTrue((picks == true_pick).all())

    def test_15_reference_forward_with_experts(self):
        """Single-band backbone: expert logits == manual residual composition."""
        bb1 = spec.ModelSpec(name="bb1", d=64, layers=1, f=128, heads=1, vocab=96)
        ex1 = spec.ModelSpec(name="ex1", d=96, layers=1, f=192, heads=1, vocab=96)
        bb_path = os.path.join(self.tmp.name, "bb1.safetensors")
        ex_path = os.path.join(self.tmp.name, "ex1.safetensors")
        forced_path = os.path.join(self.tmp.name, "pack_forced.safetensors")
        st.save(bb_path, build_mini_model(bb1.d, bb1.f, 1, bb1.vocab, 4, seed=21))
        st.save(ex_path, build_mini_model(ex1.d, ex1.f, 1, ex1.vocab, 6, seed=22))
        sizes = spec.deterministic_groups(ex1.f, 8)
        group = 2
        gate = np.zeros((8, bb1.d), dtype=np.float32)
        gate[group] = 1.0  # every row routes to group 2
        surgery.build_pack(bb_path, ex_path, 8, forced_path, group_sizes=sizes,
                           gates={0: gate}, backbone_spec=bb1, donor_spec=ex1)
        pack = surgery.StrataExpertPack(forced_path)

        tokens = [3, 17, 5, 90, 1]
        backbone = RWKV7Reference(load_state_dict(bb_path))
        logits0, extra = backbone.forward(tokens, collect_ln2=True, collect_final_x=True)
        final0 = extra["final_x"]
        ln2_0 = extra[0]

        logits1, _ = backbone.forward(tokens, experts=pack)

        key = pack.tensors[surgery.EXPERT_KEY_FMT.format(layer=0, group=group)]
        val = pack.tensors[surgery.EXPERT_VALUE_FMT.format(layer=0, group=group)]
        residual = np.square(np.maximum(ln2_0 @ key.T, 0.0)) @ val.T
        ln_w = backbone.sd["ln_out.weight"]
        ln_b = backbone.sd["ln_out.bias"]
        expected = ((final0 + residual) - (final0 + residual).mean(axis=-1, keepdims=True))
        expected = expected / np.sqrt((expected * expected).mean(axis=-1, keepdims=True) + 1e-5) * ln_w + ln_b
        expected_logits = expected @ backbone.sd["head.weight"].T
        np.testing.assert_allclose(logits1, expected_logits, rtol=1e-3, atol=1e-4)
        # tokenizer smoke: roundtrip through the byte fallback
        tok = WorldTokenizer(None)
        ids = tok.encode("strata")
        self.assertEqual(tok.decode(ids), "strata")
        self.assertGreater(len(ids), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
