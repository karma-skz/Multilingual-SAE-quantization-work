"""SRW Q1, cross-language FVU analysis (CPU, existing data): synthetic unit tests."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srw import q1_fvu as q


def _tab(n=27, seed=0, collinear=False, effect=1.0):
    rng = np.random.default_rng(seed)
    fvu = rng.normal(size=n)
    T = (0.97 * fvu + 0.03 * rng.normal(size=n)) if collinear else rng.normal(size=n)
    N = rng.normal(size=n)
    y = effect * fvu + 0.3 * rng.normal(size=n)
    return pd.DataFrame({"language": [f"l{i}" for i in range(n)], "fvu": fvu, "tok_per_sent": T, "rms_norm": N, "I_full": y})


class Basics(unittest.TestCase):
    def test_spearman_matches_scipy(self):
        d = _tab()
        self.assertAlmostEqual(q.spearman(d.fvu, d.I_full), stats.spearmanr(d.fvu, d.I_full)[0], places=12)

    def test_partial_removes_a_confounded_predictor(self):
        rng = np.random.default_rng(1)
        n = 400
        z = rng.normal(size=n)
        x = z + 0.5 * rng.normal(size=n)
        y = z + 0.5 * rng.normal(size=n)       # y depends on z only
        self.assertGreater(q.spearman(x, y), 0.5)
        self.assertLess(abs(q.partial_spearman(x, y, [z])), 0.15)

    def test_partial_recovers_planted_effect(self):
        d = _tab(n=300, effect=1.0)
        self.assertGreater(q.partial_spearman(d.fvu, d.I_full, [d.tok_per_sent, d.rms_norm]), 0.8)

    def test_vif_flag(self):
        lo = q.vif_table(_tab(collinear=False)[["fvu", "tok_per_sent", "rms_norm"]])
        hi = q.vif_table(_tab(collinear=True)[["fvu", "tok_per_sent", "rms_norm"]])
        self.assertTrue((lo["vif"] < 10).all())
        self.assertGreater(hi.set_index("predictor").loc["fvu", "vif"], 10)
        self.assertGreater(hi.set_index("predictor").loc["tok_per_sent", "vif"], 10)
        self.assertFalse(q.identifiable(hi))
        self.assertTrue(q.identifiable(lo))

    def test_bootstrap_ci_is_deterministic_and_covers_planted(self):
        d = _tab(n=27, effect=1.0)
        r1 = q.cluster_boot(d, "fvu", "I_full", [], B=500, seed=4)
        r2 = q.cluster_boot(d, "fvu", "I_full", [], B=500, seed=4)
        self.assertEqual(r1, r2)
        self.assertLessEqual(r1["lo"], r1["point"]); self.assertLessEqual(r1["point"], r1["hi"])
        self.assertGreater(r1["lo"], 0.0)

    def test_bootstrap_ci_covers_zero_under_null(self):
        d = _tab(n=27, effect=0.0, seed=3)
        r = q.cluster_boot(d, "fvu", "I_full", ["tok_per_sent", "rms_norm"], B=500, seed=4)
        self.assertLess(r["lo"], 0.0); self.assertGreater(r["hi"], 0.0)

    def test_nan_outcome_rows_are_dropped_and_counted(self):
        d = _tab(n=20)
        d.loc[[2, 5], "I_full"] = np.nan
        r = q.cluster_boot(d, "fvu", "I_full", [], B=100, seed=4)
        self.assertEqual(r["n"], 18)

    def test_build_table_and_interaction(self):
        fid = pd.DataFrame({"precision": ["FP", "FP", "FP"], "language": ["a", "b", "c"], "fvu": [.1, .2, .3],
                            "l0": [1, 1, 1], "rms_norm": [10., 20., 30.], "rows": [100., 200., 300.]})
        rows = []
        for lang, (full, allv, err) in {"a": (.4, .15, .05), "b": (.5, .2, .1), "c": (np.nan, np.nan, np.nan)}.items():
            for part, v in (("full", full), ("all", allv), ("error", err), ("group", .01)):
                rows.append(dict(precision="INT4", language=lang, gap=.1, part=part, fraction=v))
        resc = pd.DataFrame(rows)
        tps = pd.Series({"a": 20., "b": 21., "c": 22.})
        t = q.build_table(fid, resc, tps, "INT4").set_index("language")
        self.assertAlmostEqual(t.loc["a", "I_interaction"], .4 - .15 - .05)
        self.assertAlmostEqual(t.loc["a", "fvu"], .1)
        self.assertAlmostEqual(t.loc["b", "tok_per_sent"], 21.)
        self.assertTrue(np.isnan(t.loc["c", "I_interaction"]))
        self.assertEqual(len(t), 3)


if __name__ == "__main__":
    unittest.main()
