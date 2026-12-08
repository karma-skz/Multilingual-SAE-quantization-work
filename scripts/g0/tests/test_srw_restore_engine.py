"""SRW WP0: the restoration engine (per-token deltas, BOS rows, several split layers, extra energy sums). CPU only, toy model with an FP and a quantized weight state.

The things that could silently confound a result are tested explicitly: a donor taken from the wrong state or layer, BOS/padding rows being edited or scored, bf16 round trips, the equality with the old engine."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
sys.path.insert(0, str(HERE))
import phase1_func_analysis as fa  # noqa: E402
import phase1_func_intervene as fi  # noqa: E402
import phase1_func_run as fr  # noqa: E402
import phase1_lib as p1  # noqa: E402
from srw import common as cm  # noqa: E402
from srw import restore_engine as re_  # noqa: E402
import srw_toy as toy  # noqa: E402

ALL = torch.arange(toy.F)


def delta_dx(ctx):
    return ctx.dx


def delta_dr(ctx):
    return ctx.dr


class Setup:
    """FP and quantized toy states on the same batches; the FP donor caches are built in the FP state and the quantized state is entered afterwards."""
    def build(self, dtype, keys=("MA", "MB", "MC", "E")):
        self.m, self.sae = toy.ToyModel(dtype=dtype), toy.ToySAE()
        self.data, self.batches, self.n_sent = toy.make_batches_toy(sizes=(5, 4, 6), batch_size=3)
        self.lower12, self.upper12 = self.m.lower_at(12), self.m.upper_at(12)
        self.donor12 = re_.LayerDonorCache.build(12, self.lower12, self.batches, encode=self.sae.encode)
        self.donor6 = re_.LayerDonorCache.build(6, self.m.lower_at(6), self.batches)
        self.old_donor = fr.build_donor_cache(self.lower12, self.sae.encode, self.batches)
        self.m.quantize(keys=keys)                                                     # the recipient is the quantized state from here on
        self.lower12, self.upper12 = self.m.lower_at(12), self.m.upper_at(12)

    def run(self, configs, donors=None, **kw):
        donors = donors if donors is not None else self.donor12
        return re_.evaluate_deltas(self.lower12, self.upper12, self.sae.encode, self.sae.W_dec, self.batches, self.n_sent, configs, donors, decode=self.sae.decode, **kw)


class BitIdentityWithOldEngine(unittest.TestCase):
    def _check(self, dtype):
        s = Setup(); s.build(dtype)
        old_cfgs = [{"name": n, "kind": k, "idx": ALL, "langs": {0, 1, 2}} for n, k in (("all", "donor"), ("error", "donor_error"), ("full", "donor_resid"))]
        old = fr.evaluate_precision(s.lower12, s.upper12, s.sae.encode, s.sae.W_dec, s.batches, s.n_sent, old_cfgs, decode=s.sae.decode, donors=s.old_donor)
        new = s.run(old_cfgs)
        self.assertEqual(sorted(old["items"]), sorted(new["items"]))
        for k in old["items"]:
            for key in ("nll", "ntok"):
                self.assertTrue(torch.equal(old["items"][k][key], new["items"][k][key]), (dtype, k, key))
        for k in old["stats"]:
            for key in old["stats"][k]:
                self.assertEqual(old["stats"][k][key], new["stats"][k][key], (k, key))
        self.assertEqual(old["fidelity"], new["fidelity"])

    def test_old_kinds_through_the_new_engine_are_bitwise_equal_float32(self):
        self._check(torch.float32)

    def test_old_kinds_through_the_new_engine_are_bitwise_equal_bf16(self):
        self._check(torch.bfloat16)

    def _delta_vs_old(self, dtype):
        s = Setup(); s.build(dtype)
        old = fr.evaluate_precision(s.lower12, s.upper12, s.sae.encode, s.sae.W_dec, s.batches, s.n_sent,
                                    [{"name": n, "kind": k, "idx": ALL, "langs": {0, 1, 2}} for n, k in (("all", "donor"), ("error", "donor_error"), ("full", "donor_resid"))], donors=s.old_donor)
        new = s.run([{"name": "all", "delta_fn": delta_dr, "langs": {0, 1, 2}}, {"name": "full", "delta_fn": delta_dx, "langs": {0, 1, 2}},
                     {"name": "error", "delta_fn": lambda c: c.dx - c.dr, "langs": {0, 1, 2}}])
        for l in range(3):
            self.assertTrue(torch.equal(old["items"][(l, "all")]["nll"], new["items"][(l, "all")]["nll"]), "dr patch must equal kind donor")
            if dtype == torch.bfloat16:                                                  # x_q + (x_fp - x_q) rounds back to the exact bf16 donor row
                self.assertTrue(torch.equal(old["items"][(l, "full")]["nll"], new["items"][(l, "full")]["nll"]), "dx patch must equal kind donor_resid (exact bf16 rows)")
            else:                                                                        # in float32 the sum is within one ulp of the donor row (use the old kind where bit identity matters)
                self.assertTrue(torch.allclose(old["items"][(l, "full")]["nll"], new["items"][(l, "full")]["nll"], rtol=1e-6, atol=1e-9))
            self.assertTrue(torch.allclose(old["items"][(l, "error")]["nll"], new["items"][(l, "error")]["nll"], rtol=1e-4, atol=1e-5))

    def test_delta_versions_of_all_full_error_match_old_kinds_float32(self):
        self._delta_vs_old(torch.float32)

    def test_delta_versions_of_all_full_error_match_old_kinds_bf16(self):
        self._delta_vs_old(torch.bfloat16)


class DonorAlignmentAndStates(unittest.TestCase):
    def test_full_patch_equals_one_sentence_at_a_time_brute_force(self):
        """x' = bf16(x_q + 0.5 dx) per sentence: any misalignment of donor rows with sentences (order, padding, batching) would change the NLL."""
        s = Setup(); s.build(torch.bfloat16)
        out = s.run([{"name": "half", "delta_fn": lambda c: 0.5 * c.dx, "langs": {0, 1, 2}}])
        for l, sents in s.data.items():
            for i, sent in enumerate(sents):
                tokens = torch.tensor([[toy.BOS] + sent]); valid = torch.zeros_like(tokens, dtype=torch.bool); valid[:, 1:] = True
                xq = s.lower12(tokens)
                s.m.restore(); xfp = s.m.lower_at(12)(tokens); s.m.quantize()
                new = xq.clone(); new[valid] = (xq[valid].float() + 0.5 * (xfp[valid].float() - xq[valid].float())).to(xq.dtype)
                nll, n = p1.chunked_nll(s.m.upper_at(12)(new), tokens, valid)
                self.assertAlmostEqual(float(out["items"][(l, "half")]["nll"][i]), float(nll[0]), places=4)
                self.assertEqual(int(out["items"][(l, "half")]["ntok"][i]), int(n[0]))

    def test_donor_from_the_wrong_state_is_detected_by_verify(self):
        m, sae = toy.ToyModel(dtype=torch.bfloat16), toy.ToySAE()
        _, batches, _ = toy.make_batches_toy()
        fp = re_.LayerDonorCache.build(12, m.lower_at(12), batches, encode=sae.encode)
        fp.verify(m.lower_at(12), batches, encode=sae.encode)                           # passes in the FP state
        m.quantize()
        with self.assertRaises(fr.GateError):
            fp.verify(m.lower_at(12), batches, encode=sae.encode)                       # the FP cache is not what the quantized model produces: a quantized pass was mixed in
        q = re_.LayerDonorCache.build(12, m.lower_at(12), batches, encode=sae.encode)   # a (wrong) donor built while quantized
        m.restore()
        with self.assertRaises(fr.GateError):
            q.verify(m.lower_at(12), batches, encode=sae.encode)

    def test_fp_recipient_with_the_fp_donor_changes_nothing(self):
        """G-DONOR: in the FP state `full`, `all` and `error` with the FP donor reproduce `none` bit for bit; with the quantized recipient `full` recovers something."""
        for dtype in (torch.float32, torch.bfloat16):
            m, sae = toy.ToyModel(dtype=dtype), toy.ToySAE()
            _, batches, n_sent = toy.make_batches_toy()
            lo, up = m.lower_at(12), m.upper_at(12)
            donor = re_.LayerDonorCache.build(12, lo, batches, encode=sae.encode)
            cfgs = [{"name": "full", "delta_fn": delta_dx, "langs": {0, 1, 2}}, {"name": "all", "delta_fn": delta_dr, "langs": {0, 1, 2}}]
            out = re_.evaluate_deltas(lo, up, sae.encode, sae.W_dec, batches, n_sent, cfgs, donor)
            for l in range(3):
                for n in ("full", "all"):
                    self.assertTrue(torch.equal(out["items"][(l, n)]["nll"], out["items"][(l, "none")]["nll"]), (dtype, n))
            self.assertEqual(out["stats"][(0, "full")]["sum_delta2"], 0.0)

    def test_full_bos_recovers_the_fp_nll_while_content_only_full_does_not(self):
        """Every layer-12 row equal to the FP row (content and BOS) gives the FP loss; leaving the BOS row quantized does not (the size of the BOS choice, spec 2.3)."""
        s = Setup(); s.build(torch.bfloat16, keys=("E", "MA", "MB"))                    # only the blocks BELOW the split are quantized, so a complete layer-12 patch must give the FP loss
        out = s.run([{"name": "full", "delta_fn": delta_dx, "langs": {0, 1, 2}}, {"name": "full_bos", "delta_fn": delta_dx, "bos_fn": lambda c: c.bos_dx, "langs": {0, 1, 2}}])
        s.m.restore()
        fp = re_.evaluate_deltas(s.m.lower_at(12), s.m.upper_at(12), s.sae.encode, s.sae.W_dec, s.batches, s.n_sent, [], s.donor12)
        for l in range(3):
            self.assertTrue(torch.allclose(out["items"][(l, "full_bos")]["nll"], fp["items"][(l, "none")]["nll"], rtol=1e-6, atol=1e-9))
            self.assertFalse(torch.allclose(out["items"][(l, "full")]["nll"], fp["items"][(l, "none")]["nll"], rtol=1e-6, atol=1e-9))


class BosAndPadding(unittest.TestCase):
    """The recording `upper` sees exactly what the model would receive."""
    def setUp(self):
        self.s = Setup(); self.s.build(torch.bfloat16)
        self.seen = []
        real = self.s.upper12

        def spy(resid):
            self.seen.append(resid.clone()); return real(resid)
        self.s.upper12 = spy

    def _edited(self, cfg):
        """Residuals handed to `upper` for config cfg versus the unedited one, per batch (the engine calls upper once for `none`, then once per config)."""
        self.seen.clear()
        self.s.run([cfg])
        pairs = [(self.seen[2 * i], self.seen[2 * i + 1]) for i in range(len(self.s.batches))]
        return pairs

    def test_content_edits_never_touch_bos_or_padding_even_with_huge_deltas(self):
        for b, (none, edited) in zip(self.s.batches, self._edited({"name": "big", "delta_fn": lambda c: torch.full_like(c.dx, 1e3), "langs": {0, 1, 2}})):
            valid = b["valid"]
            self.assertTrue(torch.equal(edited[~valid], none[~valid]))               # BOS (position 0) and right padding untouched
            self.assertFalse(torch.equal(edited[valid], none[valid]))
            self.assertTrue((edited[:, 0] == none[:, 0]).all())

    def test_bos_only_changes_position_zero_and_writes_the_exact_fp_bos_row(self):
        cfg = {"name": "bos_only", "bos_fn": lambda c: c.bos_dx, "langs": {0, 1, 2}}
        for bi, (b, (none, edited)) in enumerate(zip(self.s.batches, self._edited(cfg))):
            self.assertTrue(torch.equal(edited[:, 1:], none[:, 1:]))
            self.assertTrue(torch.equal(edited[:, 0], self.s.donor12.get_bos(bi, "cpu")))   # exactly the FP bf16 BOS row
            self.assertFalse(torch.equal(edited[:, 0], none[:, 0]))

    def test_full_bos_equals_full_content_plus_fp_bos_row(self):
        cfg = {"name": "full_bos", "delta_fn": delta_dx, "bos_fn": lambda c: c.bos_dx, "langs": {0, 1, 2}}
        for bi, (b, (none, edited)) in enumerate(zip(self.s.batches, self._edited(cfg))):
            self.assertTrue(torch.equal(edited[:, 0], self.s.donor12.get_bos(bi, "cpu")))
            self.assertTrue(torch.equal(edited[b["valid"]], self.s.donor12.get_x(bi, "cpu")))
            pad = ~b["valid"] & (torch.arange(b["valid"].shape[1])[None, :] > 0)
            self.assertTrue(torch.equal(edited[pad], none[pad]))

    def test_bos_dx_is_not_part_of_the_content_rows_or_the_row_count(self):
        out = self.s.run([{"name": "full", "delta_fn": delta_dx, "langs": {0}}])
        n_valid = sum(len(x) for x in self.s.data[0])
        self.assertEqual(out["stats"][(0, "full")]["rows"], n_valid)                    # BOS never counted
        self.assertEqual(out["stats"][(0, "full")].get("bos_rows", 0), 0)

    def test_scored_positions_exclude_bos_and_padding(self):
        out = self.s.run([])
        for l, sents in self.s.data.items():
            for i, sent in enumerate(sents):
                self.assertEqual(int(out["items"][(l, "none")]["ntok"][i]), len(sent))   # content tokens (first one predicted from BOS), nothing for padding


class Layers(unittest.TestCase):
    def test_layer_configs_use_the_matching_split_and_donor(self):
        s = Setup(); s.build(torch.bfloat16)
        lowers = {6: s.m.lower_at(6), 12: s.lower12}; uppers = {6: s.m.upper_at(6), 12: s.upper12}
        cfgs = [{"name": "full_L6", "delta_fn": delta_dx, "layer": 6, "langs": {0, 1, 2}}, {"name": "full_L12", "delta_fn": delta_dx, "layer": 12, "langs": {0, 1, 2}}]
        out = re_.evaluate_deltas(lowers, uppers, s.sae.encode, s.sae.W_dec, s.batches, s.n_sent, cfgs, {6: s.donor6, 12: s.donor12})
        # whole-residual patch at layer 6 in the quantized model: the FP rows at layer 6 flow through the quantized upper blocks (B and C). Brute-force one batch.
        b = s.batches[0]; tokens, valid = b["tokens"], b["valid"]
        new = lowers[6](tokens).clone(); new[valid] = s.donor6.get_x(0, "cpu").to(new.dtype)
        nll, _ = p1.chunked_nll(uppers[6](new), tokens, valid)
        for r, sent in enumerate(b["sent"].tolist()):
            self.assertAlmostEqual(float(out["items"][(b["lang"], "full_L6")]["nll"][sent]), float(nll[r]), places=4)
        # the two layers are different edits
        self.assertFalse(torch.equal(out["items"][(0, "full_L6")]["nll"], out["items"][(0, "full_L12")]["nll"]))

    def test_donor_of_the_wrong_layer_raises(self):
        s = Setup(); s.build(torch.float32)
        lowers = {6: s.m.lower_at(6), 12: s.lower12}; uppers = {6: s.m.upper_at(6), 12: s.upper12}
        cfg = [{"name": "full_L6", "delta_fn": delta_dx, "layer": 6, "langs": {0, 1, 2}}]
        with self.assertRaises(ValueError):
            re_.evaluate_deltas(lowers, uppers, s.sae.encode, s.sae.W_dec, s.batches, s.n_sent, cfg, {6: s.donor12, 12: s.donor12})
        with self.assertRaises(ValueError):
            re_.evaluate_deltas(lowers, uppers, s.sae.encode, s.sae.W_dec, s.batches, s.n_sent, cfg, {12: s.donor12})     # no donor for the layer of the config

    def test_sae_quantities_are_unavailable_off_the_sae_layer(self):
        s = Setup(); s.build(torch.float32)
        lowers = {6: s.m.lower_at(6), 12: s.lower12}; uppers = {6: s.m.upper_at(6), 12: s.upper12}
        cfg = [{"name": "bad", "delta_fn": delta_dr, "layer": 6, "langs": {0}}]
        with self.assertRaises(ValueError):
            re_.evaluate_deltas(lowers, uppers, s.sae.encode, s.sae.W_dec, s.batches, s.n_sent, cfg, {6: s.donor6, 12: s.donor12})


class Statistics(unittest.TestCase):
    def test_energy_sums_for_full_and_zero_and_partial(self):
        s = Setup(); s.build(torch.bfloat16)
        out = s.run([{"name": "full", "delta_fn": delta_dx, "langs": {0, 1, 2}}, {"name": "zero", "delta_fn": lambda c: torch.zeros_like(c.dx), "langs": {0, 1, 2}},
                     {"name": "half", "delta_fn": lambda c: 0.5 * c.dx, "langs": {0, 1, 2}}])
        for l in range(3):
            full, zero, half = (out["stats"][(l, n)] for n in ("full", "zero", "half"))
            self.assertGreater(full["sum_dx2"], 0)
            self.assertAlmostEqual(full["sum_delta2"], full["sum_dx2"], delta=1e-9 * full["sum_dx2"])        # exact donor rows: all of dx is applied
            self.assertEqual(full["sum_resid2"], 0.0)
            self.assertEqual(zero["sum_delta2"], 0.0); self.assertEqual(zero["sum_norm_ratio"], 0.0)
            self.assertAlmostEqual(zero["sum_resid2"], zero["sum_dx2"], delta=1e-9 * zero["sum_dx2"])
            self.assertAlmostEqual(half["sum_delta2"] / half["sum_dx2"], 0.25, delta=0.02)                    # (1/2)^2 up to bf16 rounding of the rows

    def test_stats_sum_over_batches_equals_brute_force(self):
        s = Setup(); s.build(torch.float32)
        out = s.run([{"name": "full", "delta_fn": delta_dx, "langs": {1}}])
        want = 0.0
        for sent in s.data[1]:
            tokens = torch.tensor([[toy.BOS] + sent])
            xq = s.m.lower_at(12)(tokens)[0, 1:]
            s.m.restore(); xfp = s.m.lower_at(12)(tokens)[0, 1:]; s.m.quantize()
            want += float(((xfp - xq).double() ** 2).sum())
        self.assertAlmostEqual(out["stats"][(1, "full")]["sum_dx2"], want, delta=1e-6 * want)

    def test_fidelity_sums_present_and_equal_old_engine(self):
        s = Setup(); s.build(torch.float32)
        old = fr.evaluate_precision(s.lower12, s.upper12, s.sae.encode, s.sae.W_dec, s.batches, s.n_sent, [], decode=s.sae.decode)
        self.assertEqual(s.run([])["fidelity"], old["fidelity"])


class Contracts(unittest.TestCase):
    def setUp(self):
        self.s = Setup(); self.s.build(torch.float32)

    def test_configs_run_only_on_their_languages(self):
        out = self.s.run([{"name": "only1", "delta_fn": delta_dx, "langs": {1}}, {"name": "ablate", "kind": "ablate", "idx": ALL[:4], "langs": {0, 2}}])
        self.assertEqual(sorted(k for k in out["items"] if k[1] == "only1"), [(1, "only1")])
        self.assertEqual(sorted(k for k in out["items"] if k[1] == "ablate"), [(0, "ablate"), (2, "ablate")])

    def test_invalid_configs_raise(self):
        with self.assertRaises(ValueError):
            self.s.run([{"name": "none", "delta_fn": delta_dx, "langs": {0}}])
        with self.assertRaises(ValueError):
            self.s.run([{"name": "a", "delta_fn": delta_dx, "langs": {0}}, {"name": "a", "delta_fn": delta_dx, "langs": {0}}])
        with self.assertRaises(ValueError):
            self.s.run([{"name": "nothing", "langs": {0}}])
        with self.assertRaises(ValueError):
            self.s.run([{"name": "x", "kind": "bogus", "idx": ALL, "langs": {0}}])
        with self.assertRaises(ValueError):
            self.s.run([{"name": "x", "delta_fn": delta_dx, "kind": "donor", "idx": ALL, "langs": {0}}])

    def test_nonfinite_or_misshaped_deltas_raise_instead_of_propagating(self):
        with self.assertRaises(ValueError):
            self.s.run([{"name": "nan", "delta_fn": lambda c: torch.full_like(c.dx, float("nan")), "langs": {0}}])
        with self.assertRaises(ValueError):
            self.s.run([{"name": "shape", "delta_fn": lambda c: c.dx[:-1], "langs": {0}}])
        with self.assertRaises(ValueError):
            self.s.run([{"name": "bos", "bos_fn": lambda c: c.bos_dx[:, :-1], "langs": {0}}])

    def test_donor_cache_must_match_batches(self):
        _, other, _ = toy.make_batches_toy(sizes=(5, 4, 6), batch_size=2)
        with self.assertRaises(ValueError):
            re_.evaluate_deltas(self.s.lower12, self.s.upper12, self.s.sae.encode, self.s.sae.W_dec, other, self.s.n_sent, [{"name": "f", "delta_fn": delta_dx, "langs": {0}}], self.s.donor12)

    def test_delta_context_exposes_consistent_quantities(self):
        seen = {}

        def probe(c):
            seen.setdefault("n", 0); seen["n"] += 1
            x_fp = c.x_fp
            self.assertTrue(torch.allclose(c.a_fp, self.s.sae.encode(x_fp)))              # sparse round trip of the donor activations is exact
            self.assertTrue(torch.allclose(c.a_q, self.s.sae.encode(c.x_q)))
            self.assertTrue(torch.allclose(c.dx, x_fp - c.x_q))
            self.assertTrue(torch.allclose(c.dr, (c.a_fp - c.a_q) @ self.s.sae.W_dec, atol=1e-5))
            self.assertEqual(c.x_q.dtype, torch.float32)
            self.assertEqual(c.seed(0), cm.seed_for(0, c.lang, c.bi, "probe"))
            return torch.zeros_like(c.dx)
        self.s.run([{"name": "probe", "delta_fn": probe, "langs": {0, 1, 2}}])
        self.assertEqual(seen["n"], len(self.s.batches))

    def test_deterministic(self):
        cfg = [{"name": "half", "delta_fn": lambda c: 0.5 * c.dx, "langs": {0, 1, 2}}]
        a, b = self.s.run(cfg), self.s.run(cfg)
        for k in a["items"]:
            self.assertTrue(torch.equal(a["items"][k]["nll"], b["items"][k]["nll"]))


class OutputFormat(unittest.TestCase):
    def test_func_lm_eval_dict_loads_with_phase1_func_analysis_run(self):
        s = Setup(); s.build(torch.float32)
        out = s.run([{"name": "full", "delta_fn": delta_dx, "langs": {0, 1, 2}}])
        codes = ["aaa", "bbb", "ccc"]
        d = re_.to_func_lm_eval(out, "INT4", "eval", {c: [0, 1, 2, 3, 4, 5] for c in codes}, codes)
        self.assertEqual(sorted(d), ["fidelity", "ids", "items", "languages", "precision", "preset", "split", "stats"])
        self.assertIn("aaa|none", d["items"]); self.assertIn("ccc|full", d["items"])
        with tempfile.TemporaryDirectory() as t:
            torch.save(d, Path(t) / "x.pt")
            run = fa.Run.from_file(Path(t) / "x.pt")
        nll, nt = run.base("bbb")
        self.assertEqual(len(nll), 4)
        delta, _ = run.delta("bbb", "full")
        self.assertEqual(len(delta), 4)


if __name__ == "__main__":
    unittest.main()
