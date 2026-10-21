"""Tests for scripts/g0/phase1_overlap.py (proposed, DECISIONS.md M-3): overlap of the non-survived feature sets of two conditions against an
independence null. Identical conditions overlap perfectly; independent draws sit at the null; a hand-computed case is exact; NaN correlations and
inactive features are excluded; the CLI reads the survival.pt format written by phase1_run.save_outputs."""
import sys, tempfile, unittest
from pathlib import Path

import numpy as np
import torch
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import phase1_overlap as ov   # noqa: E402


class Overlap(unittest.TestCase):
    def test_hand_computed_example(self):
        a = torch.tensor([0.95, 0.80, 0.85, 0.99, 0.70, 0.95])          # non-survived (<= 0.9): {1, 2, 4}
        b = torch.tensor([0.80, 0.85, 0.95, 0.99, 0.60, 0.95])          # non-survived: {0, 1, 4}
        r = ov.nonsurvived_overlap(a, b, torch.ones(6, dtype=torch.bool))
        self.assertEqual((r["n_features"], r["n_nonsurvived_a"], r["n_nonsurvived_b"], r["intersection"]), (6, 3, 3, 2))
        self.assertAlmostEqual(r["jaccard"], 2 / 4)
        e = 3 * 3 / 6
        self.assertAlmostEqual(r["jaccard_null"], e / (3 + 3 - e))
        self.assertAlmostEqual(r["hypergeom_p"], float(stats.hypergeom.sf(1, 6, 3, 3)))
        self.assertAlmostEqual(r["spearman_damage"], float(stats.spearmanr(1 - a.numpy(), 1 - b.numpy()).statistic))

    def test_identical_conditions_overlap_perfectly_and_significantly(self):
        g = torch.Generator().manual_seed(0)
        a = torch.rand(4000, generator=g) * 0.4 + 0.6
        r = ov.nonsurvived_overlap(a, a.clone(), torch.ones(4000, dtype=torch.bool))
        self.assertEqual(r["jaccard"], 1.0); self.assertLess(r["hypergeom_p"], 1e-10)

    def test_independent_conditions_sit_at_the_null(self):
        g = torch.Generator().manual_seed(1)
        a, b = torch.rand(20000, generator=g), torch.rand(20000, generator=g)
        r = ov.nonsurvived_overlap(a, b, torch.ones(20000, dtype=torch.bool))
        self.assertLess(abs(r["jaccard"] - r["jaccard_null"]), 0.01); self.assertGreater(r["hypergeom_p"], 0.001)

    def test_inactive_features_and_nan_correlations_are_excluded(self):
        a = torch.tensor([0.5, float("nan"), 0.95, 0.5])
        b = torch.tensor([0.5, 0.5, 0.95, 0.5])
        active = torch.tensor([True, True, True, False])
        r = ov.nonsurvived_overlap(a, b, active)
        self.assertEqual(r["n_features"], 2); self.assertEqual(r["intersection"], 1)

    def test_survival_threshold_is_strictly_above(self):
        a = torch.tensor([0.9, 0.95], dtype=torch.float64); b = a.clone()    # r == 0.9 exactly (float64) is NOT survived (their rule: survived r > 0.9)
        self.assertEqual(ov.nonsurvived_overlap(a, b, torch.ones(2, dtype=torch.bool))["n_nonsurvived_a"], 1)

    def test_empty_sets_give_nan_jaccard_not_an_error(self):
        a = torch.tensor([0.99, 0.98])
        r = ov.nonsurvived_overlap(a, a, torch.ones(2, dtype=torch.bool))
        self.assertTrue(np.isnan(r["jaccard"])); self.assertTrue(np.isnan(r["jaccard_null"]))


class CommandLine(unittest.TestCase):
    def test_compares_two_rungs_of_a_saved_run_over_the_pooled_fp_active_set(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "survival.pt"
            torch.save({"pooled_corr": {6: torch.tensor([0.5, 0.95, 0.8, 0.99]), 5: torch.tensor([0.4, 0.85, 0.7, 0.99])},
                        "pooled_firing_rate": torch.tensor([0.01, 0.01, 0.0001, 0.01])}, p)
            r = ov.main([str(p), "6", str(p), "5"])
        self.assertEqual(r["n_features"], 3)                                  # feature 2 is inactive (rate <= 0.001)
        self.assertEqual((r["n_nonsurvived_a"], r["n_nonsurvived_b"], r["intersection"]), (1, 2, 1))


if __name__ == "__main__":
    unittest.main()
