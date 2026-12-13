"""SRW WP0: share of the loss gap recovered, language-cluster CI, paired contrasts, Holm. The shares must be IDENTICAL to phase1_func_analysis.rescue_effect / analyse (the 10.8 / -4.4 / 41.4 % numbers)."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
import phase1_func_analysis as fa  # noqa: E402
from srw import e1_amplification as e1  # noqa: E402
from srw import gap_stats as gs  # noqa: E402

REPO = HERE.parents[2]
REAL = REPO.parent / "transfer_runs" / "func_inputs"
LANGS = ["aaa", "bbb", "ccc", "ddd"]


def _items(code, name, nll, ntok):
    return {f"{code}|{name}": {"nll": np.asarray(nll, dtype=np.float64), "ntok": np.asarray(ntok, dtype=np.int64)}}


def make_runs(seed=0, n=40, langs=LANGS, gap_by_lang=None, rec=None, k_ctrl=3):
    """FP run and a quantized run on synthetic per-sentence NLL sums. `rec[name]` = mean recovered nats per token of the config (all languages); the quantized `none` is FP + gap."""
    rng = np.random.default_rng(seed)
    rec = rec or {"rescue_all": 0.10, "rescue_error": -0.04, "rescue_full": 0.40}
    fp_items, q_items = {}, {}
    for j, c in enumerate(langs):
        ntok = rng.integers(5, 30, n)
        base = ntok * (2.0 + 0.3 * j) + rng.normal(0, 1, n)
        gap = (gap_by_lang or {}).get(c, 0.25)
        q_none = base + ntok * gap + rng.normal(0, 1.0, n)
        fp_items.update(_items(c, "none", base, ntok)); q_items.update(_items(c, "none", q_none, ntok))
        for name in ("zero_K64@%s" % c,):
            for it, off in ((fp_items, 0.1), (q_items, 0.2)):
                none = it[f"{c}|none"]["nll"]
                it.update(_items(c, name, none + ntok * off + rng.normal(0, 0.3, n), ntok))
        for r in range(k_ctrl):
            for it in (fp_items, q_items):
                none = it[f"{c}|none"]["nll"]
                it.update(_items(c, f"ctrl{r}_K64@{c}", none + ntok * 0.02 + rng.normal(0, 0.3, n), ntok))
        for name, v in rec.items():
            q_items.update(_items(c, name, q_none - ntok * v + rng.normal(0, 0.5, n), ntok))
        q_items.update(_items(c, f"rescue_K64@{c}", q_none - ntok * 0.02 + rng.normal(0, 0.5, n), ntok))
        for r in range(k_ctrl):
            q_items.update(_items(c, f"rescuectrl{r}_K64@{c}", q_none - ntok * 0.01 + rng.normal(0, 0.5, n), ntok))
    ids = {c: list(range(n)) for c in langs}
    fp = fa.Run("FP", fp_items, {}, {}, langs, ids)
    q = fa.Run("INT4", q_items, {}, {}, langs, ids)
    return q, fp


class ShareIdentity(unittest.TestCase):
    def test_share_reproduces_phase1_func_analysis(self):
        q, fp = make_runs()
        D = fa.draws(40, 500, 0)
        for code in LANGS:
            ref = fa.rescue_effect(q, fp, code, "K64", D)
            for part, name in fa.RESCUE_PARTS:
                t = gs.share_table(q, fp, name, languages=[code], D=D)["languages"][code]
                f = ref["fraction"][part]
                self.assertEqual(t["share"]["point"], f["point"]); self.assertEqual(t["share"]["lo"], f["lo"]); self.assertEqual(t["share"]["hi"], f["hi"])
                self.assertTrue(np.array_equal(t["share"]["samples"], f["samples"]))
                self.assertEqual(t["rec"]["point"], ref["recovered"][part]["point"]); self.assertTrue(np.array_equal(t["rec"]["samples"], ref["recovered"][part]["samples"]))
                self.assertEqual(t["gap"]["point"], ref["gap"]["point"]); self.assertTrue(np.array_equal(t["gap"]["samples"], ref["gap"]["samples"]))
            # the group and its control draws (mean over draws of the per-sentence recovered amounts), with the per-language "{code}" template
            g = gs.share_table(q, fp, "rescue_K64@{code}", languages=[code], D=D)["languages"][code]["share"]
            self.assertEqual(g["point"], ref["fraction"]["group"]["point"])
            c = gs.share_table(q, fp, [f"rescuectrl{r}_K64@{{code}}" for r in range(3)], languages=[code], D=D)["languages"][code]["share"]
            self.assertEqual(c["point"], ref["fraction"]["control"]["point"]); self.assertTrue(np.array_equal(c["samples"], ref["fraction"]["control"]["samples"]))

    def test_macro_reproduces_analyse_macro_fraction_bitwise(self):
        q, fp = make_runs(seed=3)
        with tempfile.TemporaryDirectory() as t:
            res = fa.analyse({"FP": fp, "INT4": q}, t, K="K64", n_boot=300, seed=0)
        mf = res["rescue"]["INT4"]["macro_fraction"]
        D = fa.draws(40, 300, 0)
        for key, name in fa.RESCUE_PARTS:
            m = gs.share_table(q, fp, name, D=D)["macro"]
            self.assertEqual(m["point"], mf[key]["point"]); self.assertEqual(m["lo"], mf[key]["lo"]); self.assertEqual(m["hi"], mf[key]["hi"]); self.assertEqual(m["n_languages"], mf[key]["n_languages"])

    def test_default_draws_are_the_analyse_defaults(self):
        q, fp = make_runs()
        a = gs.share_table(q, fp, "rescue_full")
        b = gs.share_table(q, fp, "rescue_full", D=fa.draws(40, 2000, 0))
        self.assertEqual(a["macro"]["point"], b["macro"]["point"]); self.assertEqual(a["macro"]["lo"], b["macro"]["lo"])


class MinGapRule(unittest.TestCase):
    def test_gap_lower_bound_below_threshold_gives_no_share_but_keeps_raw_recovery(self):
        q, fp = make_runs(gap_by_lang={"bbb": 0.002, "ccc": 0.0})
        tab = gs.share_table(q, fp, "rescue_full")
        for c in ("bbb", "ccc"):
            self.assertIsNone(tab["languages"][c]["share"])
            self.assertIsNotNone(tab["languages"][c]["rec"]["point"])                      # raw nats per token are always reported
        self.assertEqual(tab["defined"], ["aaa", "ddd"]); self.assertEqual(tab["macro"]["n_languages"], 2)
        want = np.mean([tab["languages"][c]["share"]["point"] for c in ("aaa", "ddd")])
        self.assertAlmostEqual(tab["macro"]["point"], want, places=12)

    def test_threshold_is_the_bootstrap_2_5_percentile_not_the_point(self):
        q, fp = make_runs(gap_by_lang={"aaa": 0.021})                                       # point above 0.02, lower bound below
        tab = gs.share_table(q, fp, "rescue_full", languages=["aaa"])
        lo = np.percentile(tab["languages"]["aaa"]["gap"]["samples"], 2.5)
        self.assertEqual(tab["languages"]["aaa"]["share"] is None, not lo > 0.02)
        loose = gs.share_table(q, fp, "rescue_full", languages=["aaa"], min_gap=-1.0)
        self.assertIsNotNone(loose["languages"]["aaa"]["share"])

    def test_all_undefined_gives_no_macro(self):
        q, fp = make_runs(gap_by_lang={c: 0.001 for c in LANGS})
        tab = gs.share_table(q, fp, "rescue_full")
        self.assertIsNone(tab["macro"]); self.assertEqual(tab["defined"], [])
        self.assertIsNone(gs.cluster_ci(tab))


class ClusterAndContrasts(unittest.TestCase):
    def setUp(self):
        self.q, self.fp = make_runs(seed=5, n=60, rec={"rescue_all": 0.10, "rescue_error": -0.04, "rescue_full": 0.40, "ra2": 0.10, "rb": 0.30, "rc": 0.10})
        self.D = fa.draws(60, 400, 0)

    def tab(self, name, **kw):
        return gs.share_table(self.q, self.fp, name, D=self.D, **kw)

    def test_language_cluster_ci_resamples_languages_with_replacement(self):
        t = self.tab("rescue_full")
        pts = np.array([t["languages"][c]["share"]["point"] for c in t["defined"]])
        r = gs.cluster_ci(t, B=500, seed=1)
        rng = np.random.default_rng(1)
        want = np.array([pts[rng.integers(0, len(pts), len(pts))].mean() for _ in range(500)])
        np.testing.assert_allclose(np.sort(r["samples"]), np.sort(want))
        self.assertAlmostEqual(r["lo"], float(np.percentile(want, 2.5))); self.assertAlmostEqual(r["hi"], float(np.percentile(want, 97.5)))
        self.assertAlmostEqual(r["point"], float(pts.mean()))
        self.assertEqual(r["n_languages"], 4)

    def test_cluster_ci_is_degenerate_when_all_languages_agree(self):
        t = {"defined": ["a", "b", "c"], "languages": {c: {"share": {"point": 0.3}} for c in "abc"}, "macro": {"point": 0.3}}
        r = gs.cluster_ci(t, B=100, seed=1)
        self.assertEqual((r["lo"], r["hi"]), (0.3, 0.3))

    def test_contrast_uses_the_same_draws_and_matches_difference_of_macros(self):
        t1, t2 = self.tab("rescue_full"), self.tab("rescue_all")
        c = gs.contrast(t1, t2)
        np.testing.assert_array_equal(c["samples"], t1["macro"]["samples"] - t2["macro"]["samples"])
        self.assertAlmostEqual(c["point"], t1["macro"]["point"] - t2["macro"]["point"], places=12)
        lo, hi = e1.pct_ci(c["samples"]); self.assertEqual((c["lo"], c["hi"]), (lo, hi))
        self.assertEqual(c["p"], e1.boot_p_two_sided(c["samples"], 0.0))

    def test_paired_contrast_is_tighter_than_unpaired_for_correlated_configs(self):
        a, b = self.tab("rescue_all"), self.tab("ra2")                                        # same effect size, independent noise, same sentences
        c = gs.contrast(a, b)
        w = lambda s: np.subtract(*np.percentile(s, [97.5, 2.5]))
        self.assertLess(w(c["samples"]), 1.2 * np.hypot(w(a["macro"]["samples"]), w(b["macro"]["samples"])))
        self.assertTrue(np.isfinite(c["p"]))

    def test_contrast_refuses_different_defined_language_sets_or_different_draws(self):
        a = self.tab("rescue_all"); b = self.tab("rescue_full", languages=["aaa", "bbb"])
        with self.assertRaises(ValueError):
            gs.contrast(a, b)
        other = gs.share_table(self.q, self.fp, "rescue_full", D=fa.draws(60, 400, 1))
        with self.assertRaises(ValueError):
            gs.contrast(a, other)

    def test_interaction_is_macro_of_sum_minus_parts_on_paired_draws(self):
        full, a, e = self.tab("rescue_full"), self.tab("rescue_all"), self.tab("rescue_error")
        i = gs.interaction(full, a, e)
        np.testing.assert_array_equal(i["samples"], full["macro"]["samples"] - a["macro"]["samples"] - e["macro"]["samples"])
        self.assertAlmostEqual(i["point"], full["macro"]["point"] - a["macro"]["point"] - e["macro"]["point"], places=12)
        self.assertGreater(i["point"], 0.2)                                                  # 0.40 - 0.10 - (-0.04) in nats; shares scaled by the 0.25 gap

    def test_mean_of_configs_is_the_share_of_the_mean_recovery(self):
        m = self.tab(["rescue_all", "rb", "rc"])
        parts = [self.tab(n)["macro"]["point"] for n in ("rescue_all", "rb", "rc")]
        self.assertAlmostEqual(m["macro"]["point"], float(np.mean(parts)), places=10)


class Holm(unittest.TestCase):
    def test_adjusted_p_known_example(self):
        np.testing.assert_allclose(gs.holm_adjust([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_adjusted_p_is_consistent_with_e1_holm_rejections(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            p = rng.uniform(0, 0.08, 7) ** 2
            np.testing.assert_array_equal(gs.holm_adjust(p) <= 0.05, e1.holm(p, 0.05))

    def test_family_helper_returns_rejections_in_input_order(self):
        fam = {"a": {"p": 0.001}, "b": {"p": 0.2}, "c": {"p": 0.02}}
        out = gs.holm_family(fam)
        self.assertTrue(out["a"]["reject"]); self.assertFalse(out["b"]["reject"]); self.assertTrue(out["c"]["reject"])
        self.assertAlmostEqual(out["c"]["p_holm"], 0.04)
        self.assertEqual(out["a"]["p"], 0.001)                                              # the input is not mutated
        self.assertNotIn("p_holm", fam["a"])


@unittest.skipUnless((REAL / "gptq_rescue" / "func_lm_eval_INT4.pt").exists() and (REAL / "gptq_rescue" / "func_lm_eval_FP.pt").exists() and (REAL / "analysis_gptq_rescue" / "analysis.json").exists(),
                     "the old GPTQ rescue item files are not on this machine")
class RealData(unittest.TestCase):
    def test_reproduces_0108_minus0044_0414_and_the_published_analysis(self):
        import json
        q = fa.Run.from_file(REAL / "gptq_rescue" / "func_lm_eval_INT4.pt"); fp = fa.Run.from_file(REAL / "gptq_rescue" / "func_lm_eval_FP.pt")
        ref = json.loads((REAL / "analysis_gptq_rescue" / "analysis.json").read_text())["rescue"]["INT4"]["macro_fraction"]
        D = fa.draws(len(next(iter(fp.ids.values()))), 2000, 0)
        for key, name, want in (("all", "rescue_all", 0.108), ("error", "rescue_error", -0.044), ("full", "rescue_full", 0.414)):
            m = gs.share_table(q, fp, name, D=D)["macro"]
            self.assertAlmostEqual(m["point"], want, places=3)
            self.assertEqual(m["n_languages"], 27)
            self.assertAlmostEqual(m["point"], ref[key]["point"], places=12)               # identical to the saved analysis, not only to three decimals
            self.assertAlmostEqual(m["lo"], ref[key]["lo"], places=12); self.assertAlmostEqual(m["hi"], ref[key]["hi"], places=12)


if __name__ == "__main__":
    unittest.main()
