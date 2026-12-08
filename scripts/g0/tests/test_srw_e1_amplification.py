"""SRW experiment E1 (stages 1-2, CPU): what kind of amplification is the INT4 increase in excess harm? Synthetic unit tests."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srw import e1_amplification as e1


def _lang(n=40, ntok=10, base_fp=2.0, base_q=2.1, e_fp=0.1, e_q=0.2, ctrl_harm=0.01, k=3, rng=None, noise=0.0):
    """One language: per-sentence NLL sums for none / group / k controls at FP and at the quantized state, with per-token excess e_fp / e_q."""
    rng = rng or np.random.default_rng(0)
    nt = np.full(n, ntok, dtype=np.int64)

    def state(base, e):
        none = base * nt + noise * rng.standard_normal(n)
        ctrls = np.stack([none + ctrl_harm * nt + noise * rng.standard_normal(n) for _ in range(k)])
        group = ctrls.mean(0) + e * nt + noise * rng.standard_normal(n)
        return {"none": none, "group": group, "ctrls": ctrls}
    return {"ntok": nt, "fp": state(base_fp, e_fp), "q": state(base_q, e_q)}


class Basics(unittest.TestCase):
    def test_sentence_excess_is_group_minus_mean_control(self):
        g = np.array([5.0, 7.0]); c = np.array([[1.0, 2.0], [3.0, 4.0]])
        np.testing.assert_allclose(e1.sentence_excess(g, c), [3.0, 4.0])

    def test_pooled_is_ratio_of_sums_and_vectorises_over_draws(self):
        x = np.array([1.0, 3.0]); nt = np.array([1, 3])
        self.assertAlmostEqual(e1.pooled(x, nt), 1.0)
        D = np.array([[0, 0], [1, 1], [0, 1]])
        np.testing.assert_allclose(e1.pooled(x, nt, D), [1.0, 1.0, 1.0])

    def test_holm_step_down(self):
        np.testing.assert_array_equal(e1.holm([0.01, 0.04, 0.03, 0.005], 0.05), [True, False, False, True])
        np.testing.assert_array_equal(e1.holm([0.001, 0.001], 0.05), [True, True])

    def test_bootstrap_p_two_sided(self):
        s = np.ones(99)
        self.assertAlmostEqual(e1.boot_p_two_sided(s), 2 / 100)
        s = np.r_[np.ones(50), -np.ones(50)]
        self.assertEqual(e1.boot_p_two_sided(s), 1.0)

    def test_spearman_rows(self):
        x = np.array([[1.0, 2, 3, 4], [1, 2, 3, 4]]); y = np.array([[2.0, 4, 6, 8], [4.0, 3, 2, 1]])
        np.testing.assert_allclose(e1.spearman_rows(x, y), [1.0, -1.0])

    def test_split_halves_disjoint_and_cover(self):
        A, B = e1.split_halves(11, 5, seed=0)
        for a, b in zip(A, B):
            self.assertEqual(len(set(a) & set(b)), 0)
            self.assertEqual(sorted(np.r_[a, b].tolist()), list(range(11)))


class LanguageLevel(unittest.TestCase):
    def test_metrics_recover_known_values(self):
        L = _lang(e_fp=0.1, e_q=0.25, base_fp=2.0, base_q=2.5)
        m = e1.language_metrics(e1.prepare(L))
        self.assertAlmostEqual(m["E_fp"], 0.1); self.assertAlmostEqual(m["E_q"], 0.25)
        self.assertAlmostEqual(m["dE"], 0.15); self.assertAlmostEqual(m["ratio"], 2.5)
        self.assertAlmostEqual(m["gap"], 0.5); self.assertAlmostEqual(m["gap_share"], 0.3)
        self.assertAlmostEqual(m["nE_fp"], 0.05); self.assertAlmostEqual(m["nE_q"], 0.1)
        self.assertAlmostEqual(m["nratio"], 2.0)

    def test_language_table_ci_and_holm_flags(self):
        rng = np.random.default_rng(1)
        data = {"aaa": _lang(n=200, e_fp=0.1, e_q=0.3, noise=0.2, rng=rng),      # clear increase
                "bbb": _lang(n=200, e_fp=0.1, e_q=0.1, noise=0.2, rng=rng)}      # no change
        tab, samples = e1.language_table(data, n_boot=500, seed=0)
        a = tab.set_index("language")
        self.assertTrue(a.loc["aaa", "dE_lo"] > 0 and a.loc["aaa", "holm_dE_pos"])
        self.assertFalse(a.loc["bbb", "holm_dE_pos"])
        self.assertEqual(samples["aaa"]["dE"].shape, (500,))


class Aggregates(unittest.TestCase):
    def test_three_bootstraps_bracket_the_point(self):
        rng = np.random.default_rng(2)
        langs = {f"l{i}": _lang(n=100, e_fp=0.05 * (i + 1), e_q=0.05 * (i + 1) + 0.02, noise=0.05, rng=rng) for i in range(8)}
        tab, samples = e1.language_table(langs, n_boot=300, seed=0)
        agg = e1.aggregate(tab, samples, n_boot=300, seed=0).set_index("statistic")
        r = agg.loc["median_dE"]
        self.assertAlmostEqual(r["point"], 0.02, places=2)
        for kind in ("sent", "lang", "two_stage"):
            self.assertTrue(r[f"{kind}_lo"] <= r["point"] <= r[f"{kind}_hi"])
        self.assertEqual(agg.loc["n_dE_positive", "point"], 8)


class AdditiveVsMultiplicative(unittest.TestCase):
    EFP = np.array([0.01, 0.03, 0.1, 0.2, 0.4, 0.8, 1.5, 3.0])

    def test_additive_signature(self):
        s = e1.shape_tests(self.EFP, self.EFP + 0.05)
        self.assertAlmostEqual(s["ols_slope"], 1.0); self.assertAlmostEqual(s["ols_intercept"], 0.05)
        self.assertLess(s["loglog_slope"], 0.95)
        self.assertAlmostEqual(s["rho_ratio_efp"], -1.0)
        self.assertLess(s["err_additive"], s["err_multiplicative"])

    def test_multiplicative_signature(self):
        s = e1.shape_tests(self.EFP, 1.3 * self.EFP)
        self.assertAlmostEqual(s["ols_slope"], 1.3); self.assertAlmostEqual(s["ols_intercept"], 0.0)
        self.assertAlmostEqual(s["loglog_slope"], 1.0)
        self.assertAlmostEqual(s["rho_dE_efp"], 1.0)
        self.assertLess(s["err_multiplicative"], s["err_additive"])

    def test_noise_null_separates_models(self):
        rng = np.random.default_rng(3)
        efp = np.geomspace(0.01, 3.0, 20)
        nfp = 0.002 * rng.standard_normal((400, 20)); nq = 0.002 * rng.standard_normal((400, 20))
        mult = e1.corr_null(efp, nfp, nq, "mult", 1.3)
        add = e1.corr_null(efp, nfp, nq, "add", 0.05)
        self.assertLess(abs(np.median(mult["rho_ratio_efp"])), 0.5)
        self.assertLess(np.median(add["rho_ratio_efp"]), -0.9)
        self.assertGreater(np.median(mult["rho_dE_efp"]), 0.9)

    def test_heterogeneous_permutation_nulls(self):
        rng = np.random.default_rng(6)
        efp = np.geomspace(0.01, 3.0, 25)
        eq_add = efp + rng.uniform(0.0, 0.1, 25)             # additive, size independent of E_fp
        eq_mult = efp * rng.uniform(1.0, 1.6, 25)            # multiplicative, ratio independent of E_fp
        na = e1.perm_shape_null(efp, eq_add, 500, seed=0); nm = e1.perm_shape_null(efp, eq_mult, 500, seed=0)
        self.assertEqual(na["add_het_rho_ratio_efp"].shape, (500,))
        # additive data: ratio correlation looks like the additive null, dE correlation is far below the multiplicative null
        self.assertLess(np.mean(na["mult_het_rho_dE_efp"] <= e1.shape_tests(efp, eq_add)["rho_dE_efp"]), 0.05)
        # multiplicative data: ratio correlation is far above the additive null
        self.assertLess(np.mean(nm["add_het_rho_ratio_efp"] >= e1.shape_tests(efp, eq_mult)["rho_ratio_efp"]), 0.05)


class SentenceLevel(unittest.TestCase):
    def test_uniform_increase_is_not_concentrated(self):
        L = e1.prepare(_lang(n=100, e_fp=0.1, e_q=0.2))
        L["base_fp"] = L["base_fp"] + np.linspace(0, 50, 100)      # spread of baseline losses
        s = e1.sentence_summary_one(L)
        self.assertAlmostEqual(s["share_pos"], 1.0)
        self.assertAlmostEqual(s["top10_basefp_share"], 0.1, places=6)
        self.assertAlmostEqual(s["dE_trim5"], 0.1, places=6)

    def test_increase_in_one_sentence_is_concentrated(self):
        L = e1.prepare(_lang(n=100, e_fp=0.1, e_q=0.1, base_q=2.0))
        L["d_q"] = L["d_q"].copy(); L["d_q"][7] += 50.0
        L["base_fp"] = L["base_fp"].copy(); L["base_fp"][7] += 100.0      # the highest-loss sentence
        s = e1.sentence_summary_one(L)
        self.assertAlmostEqual(s["share_pos"], 0.01)
        self.assertAlmostEqual(s["top10_basefp_share"], 1.0)
        self.assertAlmostEqual(s["dE_trim5"], 0.0, places=9)
        self.assertEqual(s["n_for_half"], 1)

    def test_quartiles_by_damage(self):
        L = e1.prepare(_lang(n=8, e_fp=0.1, e_q=0.1))
        L["base_q"] = L["base_q"] + np.arange(8) * L["ntok"]         # increasing damage
        L["d_q"] = L["d_q"] + np.arange(8) * 0.1 * L["ntok"]            # increase tracks damage
        q = e1.quartiles_one(L, by="dbase")
        self.assertEqual(len(q), 4)
        self.assertTrue(np.all(np.diff([r["dE"] for r in q]) > 0))
        self.assertAlmostEqual(q[0]["ratio"], (0.1 + 0.05) / 0.1)

    def test_control_split_agreement_one_when_controls_identical(self):
        rng = np.random.default_rng(4)
        L = _lang(n=50, noise=0.3, rng=rng)
        for s in ("fp", "q"):
            L[s]["ctrls"] = np.repeat(L[s]["ctrls"][:1], 3, axis=0)
        self.assertAlmostEqual(e1.control_split_agreement(e1.prepare(L)), 1.0)

    def test_control_draw_dE_one_value_per_draw(self):
        L = _lang(n=20, e_fp=0.1, e_q=0.3, base_q=2.0)
        L["q"]["ctrls"][1] = L["q"]["ctrls"][1] + 0.05 * L["ntok"]          # draw 1 is more harmful at q -> smaller excess for that draw
        v = e1.control_draw_dE(e1.prepare(L))
        self.assertEqual(v.shape, (3,))
        self.assertAlmostEqual(v[0], 0.2, places=9)                       # draw 0 unchanged: 0.3 - 0.1
        self.assertAlmostEqual(v[1], 0.2 - 0.05, places=9)                # draw 1 more harmful at q
        self.assertAlmostEqual(e1.language_metrics(e1.prepare(L))["dE"], v.mean(), places=9)   # mean over draws = pooled dE

    def test_control_draw_E_means_equal_pooled(self):
        rng = np.random.default_rng(7)
        P = e1.prepare(_lang(n=30, e_fp=0.1, e_q=0.3, noise=0.2, rng=rng))
        efp, eq = e1.control_draw_E(P)
        m = e1.language_metrics(P)
        self.assertAlmostEqual(efp.mean(), m["E_fp"], places=9); self.assertAlmostEqual(eq.mean(), m["E_q"], places=9)
        np.testing.assert_allclose(eq - efp, e1.control_draw_dE(P))

    def test_total_se_combines_components(self):
        se, sb, sc = e1.total_se(np.array([0.0, 2.0]), np.array([1.0, 3.0, 5.0]))
        self.assertAlmostEqual(sb, np.sqrt(2.0)); self.assertAlmostEqual(sc, 2.0 / np.sqrt(3))
        self.assertAlmostEqual(se, np.sqrt(2.0 + 4.0 / 3))

    def test_permutation_null_centred_on_zero(self):
        rng = np.random.default_rng(5)
        xs = [rng.standard_normal(60) for _ in range(5)]; ys = [x + 0.1 * rng.standard_normal(60) for x in xs]
        null = e1.perm_null_median_rho(xs, ys, 200, seed=0)
        self.assertLess(abs(np.mean(null)), 0.1)
