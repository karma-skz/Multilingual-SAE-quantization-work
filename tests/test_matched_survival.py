"""CPU tests for the matched selective-vs-universal survival design
(src/matched_survival.py) on synthetic data.

Run: python -m pytest tests/ -q
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

from src.matched_survival import (
    METRICS,
    analyze_matched_units,
    holm_bonferroni,
    logistic_regression,
    match_selective_units,
    mcnemar_exact,
    paired_metric_contrast,
    standardized_mean_differences,
    stratified_permutation_test,
)


def synthetic_population(n_lang=3, d_sae=3000, n_sel_per_lang=40, seed=0):
    """Log rate / log peak covariates per (language, feature). Selective
    features are rarer and have a *higher* peak than the typical universal
    feature -- the confound the old rate-only quintile design left open."""
    rng = np.random.default_rng(seed)
    log_rate = rng.normal(-4.0, 1.0, (n_lang, d_sae))
    log_peak = 0.3 * log_rate + rng.normal(2.0, 0.6, (n_lang, d_sae))
    sel_fid = rng.choice(d_sae, n_lang * n_sel_per_lang, replace=False)
    sel_lang = np.repeat(np.arange(n_lang), n_sel_per_lang)
    log_rate[sel_lang, sel_fid] = rng.normal(-5.0, 0.6, len(sel_fid))
    log_peak[sel_lang, sel_fid] = 0.3 * log_rate[sel_lang, sel_fid] + rng.normal(3.0, 0.4, len(sel_fid))
    eligible = np.ones((n_lang, d_sae), dtype=bool)
    eligible[:, sel_fid] = False
    return np.stack([log_rate, log_peak], axis=-1), eligible, sel_fid, sel_lang


def test_nn_recovers_planted_twins_within_language():
    n_lang, d = 2, 50
    X = np.random.default_rng(1).normal(size=(n_lang, d, 2))
    sel_fid, sel_lang = np.array([0, 1, 2]), np.array([0, 0, 1])
    twins = np.array([10, 11, 12])
    X[sel_lang, twins] = X[sel_lang, sel_fid]
    # A perfect twin in the *wrong* language must not be picked.
    X[1, 20] = X[0, 0]
    eligible = np.ones((n_lang, d), bool)
    eligible[:, :3] = False
    partner, dist = match_selective_units(sel_fid, sel_lang, X, eligible, method="nn")
    np.testing.assert_array_equal(partner, twins)
    np.testing.assert_allclose(dist, 0.0, atol=1e-12)


@pytest.mark.parametrize("method", ["nn", "strata"])
def test_matching_without_replacement_and_eligibility(method):
    X, eligible, sel_fid, sel_lang = synthetic_population()
    eligible[0, :500] = False  # language-specific inactivity
    partner, _ = match_selective_units(sel_fid, sel_lang, X, eligible, method=method, seed=3)
    m = partner >= 0
    assert m.mean() > 0.9
    assert len(np.unique(partner[m])) == m.sum(), "a universal feature was reused"
    assert eligible[sel_lang[m], partner[m]].all()
    assert not np.isin(partner[m], sel_fid).any()


def test_reuse_across_languages_is_unique_only_within_language():
    n_lang, d = 3, 6
    X = np.zeros((n_lang, d, 2))
    eligible = np.zeros((n_lang, d), bool)
    eligible[:, 5] = True  # one candidate, shared by every language
    sel_fid, sel_lang = np.array([0, 1, 2, 3]), np.array([0, 1, 2, 2])
    p_none, _ = match_selective_units(sel_fid, sel_lang, X, eligible, reuse="none")
    p_lang, _ = match_selective_units(sel_fid, sel_lang, X, eligible, reuse="across_languages")
    assert (p_none >= 0).sum() == 1
    assert (p_lang >= 0).sum() == 3  # once in each language; second lang-2 unit unmatched
    assert len(set(sel_lang[p_lang >= 0])) == 3


def test_strata_partner_shares_joint_cell():
    X, eligible, sel_fid, sel_lang = synthetic_population(seed=4)
    partner, _ = match_selective_units(sel_fid, sel_lang, X, eligible, method="strata", n_bins=4, seed=0)
    pool = X[eligible]
    edges = [np.quantile(pool[:, c], [0.25, 0.5, 0.75]) for c in range(2)]
    m = partner >= 0
    for c in range(2):
        a = np.digitize(X[sel_lang[m], sel_fid[m], c], edges[c])
        b = np.digitize(X[sel_lang[m], partner[m], c], edges[c])
        np.testing.assert_array_equal(a, b)


def test_caliper_leaves_far_units_unmatched():
    X = np.zeros((1, 10, 2))
    X[0, 0] = [100.0, 100.0]  # selective outlier
    X[0, 1] = [0.1, 0.0]
    eligible = np.zeros((1, 10), bool)
    eligible[0, 2:] = True
    eligible[0, 1] = False
    X[0, 2:] = np.random.default_rng(0).normal(size=(8, 2))
    partner, dist = match_selective_units(np.array([0, 1]), np.array([0, 0]), X, eligible, caliper=0.5)
    assert partner[0] == -1 and np.isnan(dist[0])
    assert partner[1] >= 0


def test_rate_and_peak_matching_balances_where_quintiles_do_not():
    X, eligible, sel_fid, sel_lang = synthetic_population(seed=5)
    names = ["log_rate", "log_peak"]
    sel = X[sel_lang, sel_fid]
    before = standardized_mean_differences(sel, X[eligible], names)
    assert abs(before["log_peak"]) > 0.5
    p_nn, _ = match_selective_units(sel_fid, sel_lang, X, eligible, method="nn")
    m = p_nn >= 0
    after = standardized_mean_differences(sel[m], X[sel_lang[m], p_nn[m]], names)
    assert max(abs(v) for v in after.values()) < 0.1, after
    # Old design: firing-rate quintiles only -> peak activation stays confounded.
    p_q, _ = match_selective_units(sel_fid, sel_lang, X[..., :1], eligible, method="strata", n_bins=5)
    m = p_q >= 0
    quint = standardized_mean_differences(sel[m], X[sel_lang[m], p_q[m]], names)
    assert abs(quint["log_peak"]) > 0.5, quint


def test_peak_matching_removes_spurious_selectivity_effect():
    """Survival depends only on peak activation. Selective features have
    higher peaks, so a naive contrast shows a 'selectivity' effect; matching
    on rate+peak (and the covariate-adjusted regression) must not."""
    X, eligible, sel_fid, sel_lang = synthetic_population(n_sel_per_lang=150, d_sae=6000, seed=6)
    rng = np.random.default_rng(7)
    p_surv = 1 / (1 + np.exp(-(3.0 * (X[..., 1] - 1.2))))
    survived = rng.random(p_surv.shape) < p_surv

    naive = mcnemar_exact(survived[sel_lang, sel_fid], survived[sel_lang, rng.choice(np.flatnonzero(eligible[0]),
                                                                                     len(sel_fid), replace=False)])
    assert naive["p_value"] < 1e-3

    partner, _ = match_selective_units(sel_fid, sel_lang, X, eligible, method="nn")
    m = partner >= 0
    matched = mcnemar_exact(survived[sel_lang[m], sel_fid[m]], survived[sel_lang[m], partner[m]])
    assert matched["p_value"] > 0.01, matched

    ll, ff = np.nonzero(eligible)
    keep = rng.choice(len(ll), 10000, replace=False)
    L = np.concatenate([sel_lang, ll[keep]])
    F = np.concatenate([sel_fid, ff[keep]])
    S = np.concatenate([np.ones(len(sel_fid)), np.zeros(len(keep))])
    fit = logistic_regression(np.column_stack([S, X[L, F]]), survived[L, F].astype(float),
                              ["is_selective", "log_rate", "log_peak"], cluster=F)
    assert fit["coefficients"]["is_selective"]["p_value"] > 0.01
    assert fit["coefficients"]["log_peak"]["coef"] == pytest.approx(3.0, abs=0.4)


def test_logistic_regression_recovers_coefficients_and_flags_degenerate_outcomes():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20000, 2))
    y = (rng.random(20000) < 1 / (1 + np.exp(-(0.5 + 1.0 * X[:, 0] - 2.0 * X[:, 1])))).astype(float)
    fit = logistic_regression(X, y, ["a", "b"])
    c = fit["coefficients"]
    assert fit["converged"] and not fit["separation_suspected"]
    assert c["intercept"]["coef"] == pytest.approx(0.5, abs=0.1)
    assert c["a"]["coef"] == pytest.approx(1.0, abs=0.1)
    assert c["b"]["coef"] == pytest.approx(-2.0, abs=0.15)
    clustered = logistic_regression(X, y, ["a", "b"], cluster=np.arange(20000) // 1)
    assert clustered["coefficients"]["a"]["se"] == pytest.approx(c["a"]["se"], rel=0.1)
    assert logistic_regression(X, np.ones(20000), ["a", "b"])["status"] == "no_outcome_variation"
    assert logistic_regression(X[:0], y[:0], ["a", "b"])["status"] == "empty"


def test_mcnemar_and_paired_contrast():
    x = np.array([True] * 10 + [True] * 5)
    y = np.array([False] * 10 + [True] * 5)
    res = mcnemar_exact(x, y)
    assert (res["sel_only"], res["univ_only"]) == (10, 0)
    assert res["p_value"] == pytest.approx(2 * 0.5 ** 10)

    rs = np.array([0.95, 0.4, np.nan, 0.99, 0.7])
    ru = np.array([0.97, 0.95, 0.9, np.nan, 0.92])
    c = paired_metric_contrast(rs, ru)
    assert c["n_pairs"] == 3 and c["n_dropped_undefined"] == 2
    assert c["selective"]["survived_pct"] == pytest.approx(100 / 3, abs=1e-2)
    assert c["matched_universal"]["survived_pct"] == 100.0
    assert c["survival_gap_pct"] == pytest.approx(-200 / 3, abs=1e-2)
    assert c["mcnemar_survival"]["univ_only"] == 2


def test_stratified_permutation_respects_strata():
    v = np.array([0.0, 0.1, 1.0, 1.1])
    a = np.array([True, True, False, False])
    # Strata coincide with groups: no within-stratum shuffle changes the labels.
    assert stratified_permutation_test(v, a, strata=a.astype(int), n_perm=200)["p_value"] == 1.0
    rng = np.random.default_rng(0)
    v = np.concatenate([rng.normal(-1, 0.2, 9), rng.normal(0, 0.2, 9)])
    a = np.arange(18) < 9
    strata = np.arange(18) % 2
    res = stratified_permutation_test(v, a, strata=strata, n_perm=2000, alternative="less")
    assert res["p_value"] < 0.01 and res["statistic"] < 0
    assert stratified_permutation_test(v, a, strata=strata, n_perm=2000, alternative="greater")["p_value"] > 0.9


def test_holm_step_down():
    res = holm_bonferroni([0.01, 0.04, 0.03])
    assert [r["significant"] for r in res] == [True, False, False]  # 0.03 > 0.05/2 stops the procedure
    assert res[0]["holm_adjusted_p"] == pytest.approx(0.03)
    assert res[2]["holm_adjusted_p"] == pytest.approx(0.06)
    assert res[1]["holm_adjusted_p"] == pytest.approx(0.06)  # monotone


def synthetic_units(n_lang=6, d=400, seed=0, selective_damage=0.0):
    rng = np.random.default_rng(seed)
    tiers = np.array(["high", "low", "high", "low", "mid", "low"])[:n_lang]
    scripts = np.array(["Latin", "Latin", "CJK", "Lao", "Thai", "Khmer"])[:n_lang]
    rate = rng.uniform(0.002, 0.05, (n_lang, d))
    peak = rng.uniform(1, 20, (n_lang, d))
    mean = rate * peak / 3
    sel_fid = np.arange(60)
    sel_lang = sel_fid % n_lang
    eligible = rate > 0.001
    eligible[:, :60] = False
    X = np.log(np.stack([rate, peak], -1))
    partner, dist = match_selective_units(sel_fid, sel_lang, X, eligible)
    data = {
        "languages": np.array([f"l{i}" for i in range(n_lang)]), "tiers": tiers, "scripts": scripts,
        "bitwidths": np.array([7, 6]), "pair_sel_fid": sel_fid, "pair_lang_idx": sel_lang,
        "pair_univ_fid": partner, "pair_distance": dist, "eligible_univ": eligible,
        "cov_rate": rate, "cov_peak": peak, "cov_mean": mean,
    }
    for b in (7, 6):
        for m in METRICS:
            r = np.clip(rng.normal(0.95 if b == 7 else 0.85, 0.08, (n_lang, d)), -1, 1)
            r[sel_lang, sel_fid] -= selective_damage
            data[f"INT{b}__{m}"] = r
    return data


def test_analyze_matched_units_end_to_end():
    res = analyze_matched_units(synthetic_units(selective_damage=0.3), n_perm=200, min_pairs_per_lang=3)
    assert res["n_matched_pairs"] == 60
    tests = res["confirmatory"]["tests"]
    assert [t["name"][:2] for t in tests] == ["H1", "H2", "H3"]
    assert tests[0]["p_value"] < 1e-3 and tests[0]["holm"]["significant"]
    assert all("holm_adjusted_p" in t["holm"] for t in tests)
    r7 = res["results_by_bitwidth"]["INT7"]
    assert set(r7["by_metric"]) == set(METRICS)
    for m in METRICS:
        s = r7["by_metric"][m]["selective"]
        assert s["survived_pct"] + s["degraded_pct"] + s["damaged_pct"] == pytest.approx(100, abs=0.01)
    assert r7["selective_features"]["count"] == 60  # legacy keys for figure code
    assert r7["quintile_matched_universal"]["survived_pct"] is not None
    lr = r7["logistic_regression"]["pearson_all"]
    assert lr["full_pool"]["coefficients"]["is_selective"]["coef"] < 0
    assert set(r7["by_resource_tier"]) == {"high", "mid", "low"}
    assert res["confirmatory"]["tests"][2]["effect"]["demoted_to_exploratory"]  # 6 < 20 languages


def test_analyze_matched_units_handles_no_selective_features():
    data = synthetic_units()
    for k in ("pair_sel_fid", "pair_lang_idx", "pair_univ_fid"):
        data[k] = data[k][:0]
    data["pair_distance"] = data["pair_distance"][:0]
    res = analyze_matched_units(data, n_perm=50)
    assert res["n_matched_pairs"] == 0 and res["confirmatory"]["tests"] == []
