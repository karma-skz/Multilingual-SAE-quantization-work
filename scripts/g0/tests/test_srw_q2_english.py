"""SRW Q2 English follow-up: each test plants a structure and checks that the helper finds exactly it (synthetic numpy data)."""
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
from srw import q2_english as qe  # noqa: E402

D = 40


def rows(rng, n):
    return rng.standard_normal((n, D))


class TestHelpers(unittest.TestCase):
    def test_script_and_latin(self):
        self.assertTrue(qe.is_latin("eng_Latn"))
        self.assertFalse(qe.is_latin("rus_Cyrl"))
        self.assertEqual(qe.script_of("zho_Hans"), "Hans")

    def test_feature_cos2_planted(self):
        e0 = np.zeros(D); e0[0] = 1
        W = np.vstack([e0 * 3, np.eye(D)[1], (e0 + np.eye(D)[2]) / np.sqrt(2)])
        c = qe.feature_cos2(qe.unit_rows(W), e0[:, None])
        np.testing.assert_allclose(c, [1.0, 0.0, 0.5], atol=1e-12)

    def test_overlap_is_carried_by_a_single_feature(self):
        rng = np.random.default_rng(0)
        v = np.zeros((D, 1)); v[5, 0] = 1
        W = rows(rng, 8)
        W[3] = v[:, 0] * 2 + 0.01 * rng.standard_normal(D)       # planted high-leverage feature
        full, loo = qe.leave_one_out_overlaps(W, list(range(8)), v)
        self.assertGreater(full, 0.9)
        self.assertEqual(int(np.argmin(loo)), 3)
        self.assertLess(loo[3], 0.3)                               # removed: only chance level (8/40 of a random unit vector at most)
        others = np.delete(loo, 3)
        self.assertTrue(np.all(others > 0.9))

    def test_greedy_removal_stops_at_random_level(self):
        rng = np.random.default_rng(1)
        v = np.zeros((D, 1)); v[0, 0] = 1
        W = rows(rng, 6); W[0] = v[:, 0]
        out = qe.greedy_leverage_removal(W, range(6), v, max_remove=2)
        self.assertIsNone(out[0][0]); self.assertGreater(out[0][1], 0.99)
        self.assertEqual(out[1][0], 0)
        self.assertLess(out[1][1], 0.3)

    def test_overlap_nested_and_orthogonal(self):
        rng = np.random.default_rng(2)
        A = rows(rng, 4)
        self.assertAlmostEqual(qe.span_overlap_rows(A, A[:2].T), 1.0, places=9)
        B = np.zeros((2, D)); B[:, 30:32] = np.eye(2)
        C = np.zeros((2, D)); C[:, 0:2] = np.eye(2)
        self.assertAlmostEqual(qe.span_overlap_rows(B, C.T), 0.0, places=12)

    def test_cross_matrix_symmetric_unit_diagonal(self):
        rng = np.random.default_rng(3)
        bases = {n: qe.qf.orthonormal_basis(rows(rng, 5)) for n in "abc"}
        names, M = qe.cross_overlap_matrix(bases)
        np.testing.assert_allclose(M, M.T)
        np.testing.assert_allclose(np.diag(M), 1.0)
        self.assertTrue(np.all(M[np.triu_indices(3, 1)] < 0.6))

    def test_pair_groups_planted_script_structure(self):
        # two shared-subspace "Latin" languages, two independent others
        rng = np.random.default_rng(4)
        shared = rows(rng, 6)
        bases = {"a": qe.qf.orthonormal_basis(shared + 0.01 * rows(rng, 6)), "b": qe.qf.orthonormal_basis(shared + 0.01 * rows(rng, 6)),
                 "c": qe.qf.orthonormal_basis(rows(rng, 6)), "d": qe.qf.orthonormal_basis(rows(rng, 6))}
        names, M = qe.cross_overlap_matrix(bases)
        s = qe.pair_group_stats(M, names, [True, True, False, False])
        self.assertGreater(s["within_flagged"], 0.9)
        self.assertLess(s["mixed"], 0.6)
        point, ci = qe.cluster_bootstrap_pair_stats(M, names, [True, True, False, False], B=100, seed=0)
        self.assertEqual(set(ci), {"within_flagged", "mixed", "within_unflagged"})
        lo, hi = ci["mixed"]
        self.assertLessEqual(lo, hi)

    def test_density_row_planted(self):
        rates = np.full((4, 5), 0.01)
        rates[0, :3] = 0.2                     # features 0..2 fire only in language 0
        r = qe.density_row(rates, 0, [0, 1, 2])
        self.assertAlmostEqual(r["own_rate"], 0.2)
        self.assertAlmostEqual(r["other_rate"], 0.01)
        self.assertAlmostEqual(r["ratio_own_over_other"], 20.0)
        self.assertAlmostEqual(r["n_other_langs_at_half_own_rate"], 0.0)
        flat = qe.density_row(rates, 1, [3, 4])         # fires evenly everywhere
        self.assertAlmostEqual(flat["share_mass_other_langs"], 0.75)
        self.assertAlmostEqual(flat["n_other_langs_at_half_own_rate"], 3.0)

    def test_feature_bootstrap_brackets_point(self):
        rng = np.random.default_rng(5)
        rates = rng.uniform(0.001, 0.05, (6, 50))
        lo, hi = qe.feature_bootstrap_ci(rates, 0, range(50), "own_rate", B=200)
        p = qe.density_row(rates, 0, range(50))["own_rate"]
        self.assertLessEqual(lo, p); self.assertGreaterEqual(hi, p)

    def test_language_contrast_direction(self):
        W = np.eye(3, D)
        act = np.array([[1.0, 0, 0], [0, 0, 0], [0, 0, 0]])
        d = qe.language_contrast_direction(W, act, 0)
        np.testing.assert_allclose(d[:3], [1.0, 0, 0])
        self.assertAlmostEqual(qe.cos(d, W[0]), 1.0)

    def test_cluster_mean_ci_brackets_mean_and_shrinks_with_n(self):
        rng = np.random.default_rng(6)
        x = rng.normal(1.0, 1.0, 27)
        m, lo, hi = qe.cluster_mean_ci(x, B=500)
        self.assertAlmostEqual(m, x.mean()); self.assertLess(lo, m); self.assertGreater(hi, m)
        m2, lo2, hi2 = qe.cluster_mean_ci(np.concatenate([x] * 4), B=500)
        self.assertLess(hi2 - lo2, hi - lo)
        self.assertEqual(qe.cluster_mean_ci([1.0, 1.0, 1.0], B=50), (1.0, 1.0, 1.0))

    def test_flagged_in_sets(self):
        self.assertEqual(qe.flagged_in_sets([[1, 2, 3], [4, 5], []], [2, 5, 9]), [[2], [5], []])

    def test_restricted_selectivity_drops_flagged_from_pool_only(self):
        import torch
        sel = {"supported": torch.tensor([True, True, True, False]), "selective": torch.tensor([False, False, True, False])}
        out = qe.restricted_selectivity(sel, np.array([False, True, False, False]))
        self.assertEqual(out["supported"].tolist(), [True, False, True, False])
        self.assertEqual(sel["supported"].tolist(), [True, True, True, False])      # original untouched


if __name__ == "__main__":
    unittest.main()
