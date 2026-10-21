"""Tests for scripts/g0/phase1_fidelity.py (proposed amendment, DECISIONS.md M-2): joint FP / quantized firing statistics collected through
run_survival's profile_sink hook. Uses the FAKE causal model of test_phase1_run.py. Requirements: the survival results are bit-identical with and
without the sink; firing-set Jaccard and active-conditioned Pearson equal a brute-force computation per language; FP and INT0 are perfect;
the equal-budget stream counts only the selected positions; protocol errors are refused."""
import sys, tempfile, unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase1_lib as p1   # noqa: E402
import phase1_fidelity as fid   # noqa: E402
from test_phase1_run import BOS, F, PAD, Fake, brute, call, corpus   # noqa: E402


def sink_for(data, bits, streams=("all",), min_union=1):
    return fid.FidelitySink(len(data), F, ["FP"] + [f"INT{b}" for b in bits], streams=streams, min_union=min_union)


def brute_joint(x, y, min_union=1):
    """Per feature, from dense [N, F] reference / quantized rows: (jaccard, active_corr) with NaN where undefined."""
    jac, act = [], []
    for j in range(x.shape[1]):
        a, b = x[:, j].numpy(), y[:, j].numpy()
        u = (a > 0) | (b > 0)
        jac.append(((a > 0) & (b > 0)).sum() / u.sum() if u.sum() else np.nan)
        if u.sum() >= min_union and a[u].std() > 0 and b[u].std() > 0:
            act.append(np.corrcoef(a[u], b[u])[0, 1])
        else:
            act.append(np.nan)
    return torch.tensor(jac, dtype=torch.float64), torch.tensor(act, dtype=torch.float64)


class SurvivalUnchanged(unittest.TestCase):
    def test_run_survival_results_are_bit_identical_with_and_without_the_sink(self):
        data = corpus()
        plain = call(Fake(), data, "mask", bits=(8, 4), batch_size=3)
        with_sink = call(Fake(), data, "mask", bits=(8, 4), batch_size=3, profile_sink=sink_for(data, (8, 4)))
        for key in ("FP", 8, 4):
            self.assertTrue(torch.equal(plain[key]["corr"], with_sink[key]["corr"]))
            self.assertEqual(plain[key]["loss_sum"], with_sink[key]["loss_sum"])


class JointMetrics(unittest.TestCase):
    def test_jaccard_and_active_correlation_equal_brute_force_per_language(self):
        data = corpus()
        s = sink_for(data, (4,))
        call(Fake(), data, "mask", bits=(4,), batch_size=2, profile_sink=s)
        res = s.result("INT4", "all")
        ref = brute(Fake(), data, "mask", bits=4)
        for l in data:
            x, y, _, _ = ref[l]
            jac, act = brute_joint(x, y)
            self.assertTrue(torch.allclose(res["jaccard"][l], jac, atol=1e-9, equal_nan=True))
            self.assertTrue(torch.allclose(res["active_corr"][l], act, atol=1e-6, equal_nan=True))
            self.assertEqual(int(res["n"][l]), len(x))

    def test_pooled_metrics_equal_brute_force_over_all_languages(self):
        data = corpus()
        s = sink_for(data, (4,))
        call(Fake(), data, "mask", bits=(4,), batch_size=2, profile_sink=s)
        ref = brute(Fake(), data, "mask", bits=4)
        x = torch.cat([ref[l][0] for l in data]); y = torch.cat([ref[l][1] for l in data])
        jac, act = brute_joint(x, y)
        pooled = s.result("INT4", "all")["pooled"]
        self.assertTrue(torch.allclose(pooled["jaccard"], jac, atol=1e-9, equal_nan=True))
        self.assertTrue(torch.allclose(pooled["active_corr"], act, atol=1e-6, equal_nan=True))

    def test_full_precision_and_restore_only_are_perfect(self):
        data = corpus()
        s = sink_for(data, (0,))
        call(Fake(), data, "mask", bits=(0,), batch_size=4, profile_sink=s)
        for cond in ("FP", "INT0"):
            r = s.result(cond, "all")["pooled"]
            fired = r["n_union"] > 0
            self.assertTrue(bool(fired.any()))
            self.assertTrue(torch.all(r["jaccard"][fired] == 1.0))
            ok = ~torch.isnan(r["active_corr"])
            self.assertTrue(bool(ok.any())); self.assertTrue(torch.allclose(r["active_corr"][ok], torch.ones(int(ok.sum()), dtype=torch.float64)))

    def test_min_union_leaves_sparse_features_undefined(self):
        data = corpus()
        s = sink_for(data, (4,), min_union=10 ** 6)
        call(Fake(), data, "mask", bits=(4,), profile_sink=s)
        self.assertTrue(bool(torch.isnan(s.result("INT4", "all")["pooled"]["active_corr"]).all()))

    def test_bos_position_is_never_counted_under_mask(self):
        data = corpus()
        s = sink_for(data, (4,))
        call(Fake(), data, "mask", bits=(4,), profile_sink=s)
        self.assertEqual([int(n) for n in s.result("FP", "all")["n"]], [sum(len(x) for x in data[l]) for l in sorted(data)])


class EqualBudgetStream(unittest.TestCase):
    def test_eq_stream_counts_only_selected_positions_and_equals_all_when_everything_is_kept(self):
        data = corpus()
        budget = p1.budget_for(data)
        keep = p1.keep_masks(data, budget, seed=0)
        s = sink_for(data, (4,), streams=("eq", "all"))
        call(Fake(), data, "mask", bits=(4,), keep=keep, profile_sink=s)
        self.assertEqual([int(n) for n in s.result("INT4", "eq")["n"]], [budget] * len(data))
        full = p1.keep_masks(data, 10 ** 9, seed=0)
        s2 = sink_for(data, (4,), streams=("eq", "all"))
        call(Fake(), data, "mask", bits=(4,), keep=full, profile_sink=s2)
        a, e = s2.result("INT4", "all")["pooled"], s2.result("INT4", "eq")["pooled"]
        self.assertTrue(torch.allclose(a["jaccard"], e["jaccard"], equal_nan=True))


class Protocol(unittest.TestCase):
    def test_update_outside_a_condition_and_unknown_conditions_are_refused(self):
        s = fid.FidelitySink(1, F, ["FP", "INT4"])
        b = p1.make_batches({0: [[5, 6, 7]]}, BOS, "mask", PAD)[0]
        with self.assertRaises(fid.FidelityError):
            s.update(b, torch.zeros(1, 4, F))
        with self.assertRaises(fid.FidelityError):
            s.start_condition("INT9")

    def test_a_quantized_condition_needs_the_fp_reference_first(self):
        s = fid.FidelitySink(1, F, ["FP", "INT4"])
        with self.assertRaises(fid.FidelityError):
            s.start_condition("INT4")

    def test_batches_must_match_the_reference_pass(self):
        data = corpus()
        s = sink_for(data, (4,))
        b = p1.make_batches(data, BOS, "mask", PAD)
        fake = Fake()
        s.start_condition("FP")
        for x in b:
            s.update(x, fake.encode(fake.forward(x["tokens"])[0].reshape(-1, 8)).reshape(*x["valid"].shape, -1))
        s.finish_condition()
        s.start_condition("INT4")
        with self.assertRaises(fid.FidelityError):
            s.update(b[1], torch.zeros(*b[1]["valid"].shape, F))                          # out of order: batch 1 where batch 0 is expected
        s2 = sink_for(data, (4,)); s2.start_condition("FP"); s2.update(b[0], torch.zeros(*b[0]["valid"].shape, F)); s2.finish_condition()
        s2.start_condition("INT4")
        with self.assertRaises(fid.FidelityError):
            s2.finish_condition()                                                         # fewer batches than the reference

    def test_tee_forwards_every_call_to_every_sink(self):
        calls = []
        class Rec:
            def __init__(self, tag): self.tag = tag
            def start_condition(self, c): calls.append((self.tag, "start", c))
            def update(self, b, f): calls.append((self.tag, "update"))
            def finish_condition(self): calls.append((self.tag, "finish"))
        t = fid.TeeSink(Rec("a"), None, Rec("b"))
        t.start_condition("FP"); t.update(None, None); t.finish_condition()
        self.assertEqual(calls, [("a", "start", "FP"), ("b", "start", "FP"), ("a", "update"), ("b", "update"), ("a", "finish"), ("b", "finish")])


class SaveAndSummary(unittest.TestCase):
    def test_save_writes_sums_and_a_summary_with_the_survival_bins(self):
        data = corpus()
        s = sink_for(data, (8, 4))
        call(Fake(), data, "mask", bits=(8, 4), profile_sink=s)
        with tempfile.TemporaryDirectory() as d:
            rows = s.save(d, "all", lang_names=[f"l{i}" for i in data], threshold=0.0)
            saved = torch.load(Path(d) / "fidelity.pt")
            self.assertEqual(saved["conditions"], ["FP", "INT8", "INT4"])
            self.assertTrue((Path(d) / "fidelity_summary.csv").exists())
        self.assertEqual([r["condition"] for r in rows], ["FP", "INT8", "INT4"])
        fp = rows[0]
        self.assertEqual(fp["jaccard_>0.9_pct"], 100.0); self.assertEqual(fp["median_jaccard"], 1.0)
        self.assertGreaterEqual(rows[1]["median_jaccard"], rows[2]["median_jaccard"])

    def test_summary_counts_only_features_active_in_full_precision(self):
        data = corpus()
        s = sink_for(data, (4,))
        call(Fake(), data, "mask", bits=(4,), profile_sink=s)
        rate = s.result("FP", "all")["pooled"]["firing_rate_fp"]
        thr = float(rate.median())
        expected = int((rate > thr).sum())
        self.assertTrue(0 < expected < F)
        rows = s.summary_rows("all", threshold=thr)
        self.assertTrue(all(r["n_active_features"] == expected for r in rows))
        j = s.result("INT4", "all")["pooled"]["jaccard"][rate > thr]
        self.assertAlmostEqual(rows[1]["median_jaccard"], float(j.median()))


class CommandLine(unittest.TestCase):
    def test_fidelity_is_refused_outside_the_mask_regime_before_any_model_is_loaded(self):
        import contextlib, io
        import phase1_run as run
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
            run.main(["--corpus", "flores", "--regime", "none", "--out", "unused", "--fidelity"])
        self.assertIn("mask regime only", err.getvalue())


if __name__ == "__main__":
    unittest.main()
