"""SRW Q1 CPU follow-ups 1-4 of the Opus verdict (out/srw/q1_opus_verdict.md): language-cluster CIs, paired INT-vs-ISO bootstrap, exploratory Spearman looks, R2-based share-per-unit tables."""
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
sys.path.insert(0, str(HERE))
import phase1_func_analysis as fa  # noqa: E402
from srw import q1_followup as fu  # noqa: E402
from srw import q1_sensitivity as sens  # noqa: E402
from test_srw_q1_analysis import make_geo  # noqa: E402
from test_srw_q1_sensitivity import CONTROLS, FLAGGED, make_runs  # noqa: E402


class ClusterContrast(unittest.TestCase):
    def test_constant_difference_has_degenerate_interval(self):
        a = {c: 0.3 + 0.1 * i for i, c in enumerate("abcde")}
        b = {c: v - 0.05 for c, v in a.items()}
        r = fu.cluster_contrast(a, b, B=200, seed=1)
        self.assertAlmostEqual(r["point"], 0.05, places=12)
        self.assertAlmostEqual(r["lo"], 0.05, places=12); self.assertAlmostEqual(r["hi"], 0.05, places=12)
        self.assertEqual(r["n_languages"], 5); self.assertEqual(r["n_positive"], 5)
        self.assertAlmostEqual(r["loo_min"], 0.05, places=12); self.assertAlmostEqual(r["loo_max"], 0.05, places=12)

    def test_point_is_mean_of_differences_and_interval_contains_it_and_is_seeded(self):
        d = np.array([0.1, -0.02, 0.03, 0.0, 0.07, 0.01])
        a = {str(i): float(x) for i, x in enumerate(d)}; b = {str(i): 0.0 for i in range(6)}
        r1, r2 = fu.cluster_contrast(a, b, B=500, seed=1), fu.cluster_contrast(a, b, B=500, seed=1)
        self.assertEqual(r1, r2)
        self.assertAlmostEqual(r1["point"], d.mean(), places=12)
        self.assertLessEqual(r1["lo"], r1["point"]); self.assertGreaterEqual(r1["hi"], r1["point"])
        self.assertEqual(r1["n_positive"], 4)                                    # strictly positive: 0.1, 0.03, 0.07, 0.01
        # leave-one-language-out range
        loo = [np.delete(d, i).mean() for i in range(6)]
        self.assertAlmostEqual(r1["loo_min"], min(loo), places=12); self.assertAlmostEqual(r1["loo_max"], max(loo), places=12)
        self.assertNotEqual(r1["lo"], fu.cluster_contrast(a, b, B=500, seed=2)["lo"])

    def test_only_common_defined_languages_are_used(self):
        a = {"x": 0.2, "y": None, "z": 0.1}; b = {"x": 0.1, "y": 0.5, "z": 0.1}
        r = fu.cluster_contrast(a, b, B=50, seed=1)
        self.assertEqual(r["languages"], ["x", "z"]); self.assertAlmostEqual(r["point"], 0.05, places=12)

    def test_interval_widens_with_heterogeneity(self):
        homog = {str(i): 0.05 + 0.001 * i for i in range(10)}; het = {str(i): 0.05 + 0.05 * (i - 5) for i in range(10)}
        zero = {str(i): 0.0 for i in range(10)}
        w = lambda r: r["hi"] - r["lo"]
        self.assertLess(w(fu.cluster_contrast(homog, zero, B=400, seed=1)), w(fu.cluster_contrast(het, zero, B=400, seed=1)))


class RestorationPoints(unittest.TestCase):
    def test_per_language_points_match_share_table(self):
        q, fp = make_runs()
        D = fa.draws(40, 200, 0)
        pts = fu.per_language_points(q, fp, lambda c: f"rescue_K64@{c}", D)
        from srw import gap_stats as gs
        t = gs.share_table(q, fp, "rescue_K64@{code}", D=D)
        for c in t["defined"]:
            self.assertAlmostEqual(pts[c], t["languages"][c]["share"]["point"], places=12)

    def test_sensitivity_b_cluster_variants(self):
        q, fp = make_runs()
        D = fa.draws(40, 200, 0)
        B = sens.group_minus_nm64(q, fp, CONTROLS, FLAGGED, D)
        rows = fu.sensitivity_b_cluster(B, B_boot=300, seed=1)
        self.assertEqual([r["variant"] for r in rows], ["all_draws", "restricted_all_draws", "clean_only"])
        self.assertEqual([r["n_languages"] for r in rows], [3, 2, 2])
        # the point of each variant is the pipeline contrast point
        for r in rows:
            self.assertAlmostEqual(r["point"], B[r["variant"]]["point"], places=12)
            self.assertLessEqual(r["lo"], r["point"] + 1e-12); self.assertGreaterEqual(r["hi"], r["point"] - 1e-12)


class IsoPaired(unittest.TestCase):
    def test_rows_for_each_stat_and_pair(self):
        geos = {"INT4": make_geo("INT4", seed=1, n_sent=12, anti=-0.6), "ISO4": make_geo("ISO4", seed=2, n_sent=12, anti=-0.8)}
        rows = fu.paired_iso_rows(geos, stats=("cos_r_x", "s_r_pool", "phi_flip", "phi_flip_pool"), B=60, seed=2)
        self.assertEqual({(r["state"], r["stat"]) for r in rows}, {("INT4", s) for s in ("cos_r_x", "s_r_pool", "phi_flip", "phi_flip_pool")})
        r = [x for x in rows if x["stat"] == "cos_r_x"][0]
        self.assertEqual(r["iso_state"], "ISO4"); self.assertEqual((r["B"], r["seed"]), (60, 2))
        for x in rows:
            self.assertLessEqual(x["lo"], x["hi"])
        # paired difference equals difference of the two macro medians
        from srw import q1_geometry as qg
        d = qg.aggregate(geos["INT4"], "cos_r_x", B=5, seed=2)["macro"] - qg.aggregate(geos["ISO4"], "cos_r_x", B=5, seed=2)["macro"]
        self.assertAlmostEqual(r["point"], d, places=10)
        self.assertAlmostEqual(r["int_macro"] - r["iso_macro"], r["point"], places=10)

    def test_missing_iso_state_is_skipped(self):
        rows = fu.paired_iso_rows({"INT4": make_geo("INT4", seed=1, n_sent=8)}, stats=("cos_r_x",), B=10, seed=2)
        self.assertEqual(rows, [])


class Spearman(unittest.TestCase):
    def test_monotone_gives_rho_one_and_is_seeded(self):
        x = {c: float(i) for i, c in enumerate("abcdefgh")}; y = {c: v ** 3 + 1 for c, v in x.items()}
        r = fu.spearman_boot(x, y, B=300, seed=5)
        self.assertAlmostEqual(r["rho"], 1.0, places=12); self.assertEqual(r["n"], 8)
        self.assertEqual(r, fu.spearman_boot(x, y, B=300, seed=5))
        self.assertLess(r["p"], 0.01)

    def test_antitone_and_missing(self):
        x = {c: float(i) for i, c in enumerate("abcdef")}; y = {c: -v for c, v in x.items()}; y["a"] = None
        r = fu.spearman_boot(x, y, B=200, seed=5)
        self.assertAlmostEqual(r["rho"], -1.0, places=12); self.assertEqual(r["n"], 5)
        self.assertLessEqual(r["lo"], r["hi"])


class R2PerUnit(unittest.TestCase):
    def test_ratio_defined_only_for_positive_r2_and_flags_small(self):
        self.assertAlmostEqual(fu.per_unit(0.02, 0.004)["share_per_r2"], 5.0, places=12)
        self.assertTrue(fu.per_unit(0.02, 0.004)["r2_small"])
        self.assertFalse(fu.per_unit(0.2, 0.25)["r2_small"])
        self.assertIsNone(fu.per_unit(0.05, -0.1)["share_per_r2"])
        self.assertIsNone(fu.per_unit(0.05, 0.0)["share_per_r2"])
        self.assertIsNone(fu.per_unit(None, 0.3)["share_per_r2"])

    def test_energy_r2_by_language_reads_stats(self):
        class R:
            stats = {"aaa|rescue_K64@aaa": {"sum_dx2": 10.0, "sum_delta2": 2.0, "sum_resid2": 8.5},
                     "aaa|nm64_0@aaa": {"sum_dx2": 10.0, "sum_delta2": 1.0, "sum_resid2": 9.5}, "aaa|nm64_1@aaa": {"sum_dx2": 10.0, "sum_delta2": 3.0, "sum_resid2": 7.5}}
        e, r2 = fu.energy_r2_language(R, "aaa", "rescue_K64@{code}")
        self.assertAlmostEqual(e, 0.2); self.assertAlmostEqual(r2, 0.15)
        e, r2 = fu.energy_r2_language(R, "aaa", ("nm64_0@{code}", "nm64_1@{code}"))
        self.assertAlmostEqual(e, 0.2); self.assertAlmostEqual(r2, 0.15)
        self.assertEqual(fu.energy_r2_language(R, "bbb", "rescue_K64@{code}"), (None, None))


if __name__ == "__main__":
    unittest.main()
