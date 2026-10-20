"""Matched selective-vs-universal survival design (final-submission RQ1/RQ2).

Fixes the three design flaws listed in reports/final_audit.md Sec. 1:
  * every selective feature is a unit (not the top-5 per language);
  * a matched universal feature is scored on the SAME tokens as its selective
    partner (the partner's peak-language devtest tokens), so the two r values
    are comparable;
  * matching uses firing rate AND peak activation (Duan (2026): peak
    activation is the strongest marginal survival predictor), computed on
    those same FP tokens, with a covariate-adjusted logistic regression as a
    robustness check.

A *unit* is a (feature, language) pair: the feature's survival scored on that
language's held-out tokens. Covariates and metrics are [n_lang, d_sae] arrays.
Pure numpy/scipy; the model-facing driver is
scripts/run_phase1_survival_quintile_matching.py.
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.special import expit

from src.survival import survival_summary

METRICS = ("pearson_all", "pearson_active", "jaccard")
COVARIATES = ("rate", "peak", "mean")


def log_covariates(rate, peak, mean, eps: float = 1e-12) -> dict[str, np.ndarray]:
    """Natural-log covariates (inputs are >= 0; eps guards never-firing features)."""
    return {
        "rate": np.log(np.maximum(rate, eps)),
        "peak": np.log(np.maximum(peak, eps)),
        "mean": np.log(np.maximum(mean, eps)),
    }


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------


def _strata(X: np.ndarray, pool: np.ndarray, n_bins: int) -> np.ndarray:
    """Joint quantile-bin id for each row of X ([..., k]), with per-covariate
    edges taken from the pooled eligible rows `pool` ([n, k])."""
    sid = np.zeros(X.shape[:-1], dtype=np.int64)
    qs = np.linspace(0, 1, n_bins + 1)[1:-1]
    for c in range(X.shape[-1]):
        edges = np.quantile(pool[:, c], qs)
        sid = sid * n_bins + np.digitize(X[..., c], edges)
    return sid


def match_selective_units(
    sel_fid: np.ndarray,
    sel_lang: np.ndarray,
    X: np.ndarray,
    eligible: np.ndarray,
    method: str = "nn",
    n_bins: int = 5,
    caliper: float | None = None,
    reuse: str = "none",
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Matches each selective unit (sel_fid[i] scored on language sel_lang[i])
    to one universal feature scored on the same language, without replacement.

    X: [n_lang, d_sae, k] matching covariates (e.g. log rate, log peak) computed
       on each language's FP tokens.
    eligible: [n_lang, d_sae] bool, universal candidates per language (the
       caller excludes selective features and inactive ones).
    method: "nn"     greedy nearest neighbour on covariates z-scored by the
                     pooled eligible SD (random processing order);
            "strata" random draw from the same joint n_bins^k quantile cell
                     (k = 1 on log rate reproduces the old quintile design).
    caliper: max standardized Euclidean distance; farther units stay unmatched.
    reuse: "none" -> each universal feature is used at most once overall;
           "across_languages" -> at most once per language.

    Returns (partner fid, -1 if unmatched; standardized distance, NaN if unmatched).
    """
    if method not in ("nn", "strata"):
        raise ValueError(f"unknown matching method {method!r}")
    if reuse not in ("none", "across_languages"):
        raise ValueError(f"unknown reuse policy {reuse!r}")
    sel_fid = np.asarray(sel_fid, dtype=np.int64)
    sel_lang = np.asarray(sel_lang, dtype=np.int64)
    n_lang, d_sae, _ = X.shape
    pool = X[eligible]
    if len(pool) == 0:
        return np.full(len(sel_fid), -1), np.full(len(sel_fid), np.nan)
    scale = pool.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    Z = X / scale

    cand = [np.flatnonzero(eligible[l]) for l in range(n_lang)]
    if method == "strata":
        sid = _strata(X, pool, n_bins)
    used = np.zeros((1 if reuse == "none" else n_lang, d_sae), dtype=bool)

    rng = np.random.default_rng(seed)
    partner = np.full(len(sel_fid), -1, dtype=np.int64)
    dist = np.full(len(sel_fid), np.nan)
    for i in rng.permutation(len(sel_fid)):
        l, f = sel_lang[i], sel_fid[i]
        c = cand[l]
        c = c[~used[0 if reuse == "none" else l, c]]
        if method == "strata":
            c = c[sid[l, c] == sid[l, f]]
        if len(c) == 0:
            continue
        d = np.sqrt(((Z[l, c] - Z[l, f]) ** 2).sum(axis=1))
        j = int(np.argmin(d)) if method == "nn" else int(rng.integers(len(c)))
        if caliper is not None and d[j] > caliper:
            continue
        partner[i], dist[i] = c[j], d[j]
        used[0 if reuse == "none" else l, c[j]] = True
    return partner, dist


def standardized_mean_differences(sel: np.ndarray, univ: np.ndarray, names) -> dict[str, float]:
    """SMD = (mean_sel - mean_univ) / sqrt((var_sel + var_univ) / 2) per column.
    |SMD| < 0.1 is the usual balance criterion (Austin, 2009)."""
    out = {}
    for c, name in enumerate(names):
        a, b = sel[:, c], univ[:, c]
        if len(a) < 2 or len(b) < 2:
            out[name] = float("nan")
            continue
        sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        out[name] = round(float((a.mean() - b.mean()) / sd), 4) if sd > 0 else 0.0
    return out


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def mcnemar_exact(x: np.ndarray, y: np.ndarray) -> dict:
    """Exact (binomial) McNemar test for paired binary outcomes x, y."""
    x, y = np.asarray(x, bool), np.asarray(y, bool)
    b, c = int((x & ~y).sum()), int((~x & y).sum())
    p = float(stats.binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0
    return {"n_pairs": int(len(x)), "sel_only": b, "univ_only": c, "p_value": p}


def paired_metric_contrast(r_sel: np.ndarray, r_univ: np.ndarray, ts: float = 0.9, td: float = 0.5) -> dict:
    """Selective vs matched-universal contrast for one metric on paired units.

    Pairs with an undefined score on either side are dropped. Survival is
    Duan (2026)'s strict r > ts. Primary test: exact McNemar on survival;
    secondary: Wilcoxon signed-rank on the paired score difference; the
    unpaired Fisher exact test is kept only for comparison with the
    mid-submission table.
    """
    ok = ~np.isnan(r_sel) & ~np.isnan(r_univ)
    rs, ru = r_sel[ok], r_univ[ok]
    out = {
        "n_pairs": int(ok.sum()),
        "n_dropped_undefined": int((~ok).sum()),
        "selective": survival_summary(rs, ts, td),
        "matched_universal": survival_summary(ru, ts, td),
    }
    if not len(rs):
        return out
    s, u = rs > ts, ru > ts
    d = rs - ru
    nz = d[d != 0]
    out["mcnemar_survival"] = mcnemar_exact(s, u)
    out["survival_gap_pct"] = round(100 * float(s.mean() - u.mean()), 3)
    out["paired_diff"] = {
        "mean": round(float(d.mean()), 5),
        "median": round(float(np.median(d)), 5),
        "wilcoxon_p": float(stats.wilcoxon(nz).pvalue) if len(nz) else 1.0,
    }
    out["fisher_unpaired_p"] = float(stats.fisher_exact([[s.sum(), (~s).sum()], [u.sum(), (~u).sum()]])[1])
    return out


def stratified_permutation_test(
    values: np.ndarray,
    is_a: np.ndarray,
    strata: np.ndarray | None = None,
    n_perm: int = 10_000,
    alternative: str = "less",
    seed: int = 0,
) -> dict:
    """Permutation test of mean(values[a]) - mean(values[b]), shuffling the
    group labels only within strata (the script-family covariate)."""
    values = np.asarray(values, float)
    is_a = np.asarray(is_a, bool)
    strata = np.zeros(len(values), int) if strata is None else np.asarray(strata)
    if is_a.all() or not is_a.any():
        return {"statistic": float("nan"), "p_value": float("nan"), "n_a": int(is_a.sum()), "n_b": int((~is_a).sum())}

    def stat(lbl):
        return values[lbl].mean() - values[~lbl].mean()

    obs = stat(is_a)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    null = np.empty(n_perm)
    lbl = is_a.copy()
    for k in range(n_perm):
        for g in groups:
            lbl[g] = rng.permutation(is_a[g])
        null[k] = stat(lbl)
    if alternative == "less":
        p = (1 + (null <= obs).sum()) / (n_perm + 1)
    elif alternative == "greater":
        p = (1 + (null >= obs).sum()) / (n_perm + 1)
    else:
        p = (1 + (np.abs(null) >= abs(obs)).sum()) / (n_perm + 1)
    return {"statistic": round(float(obs), 6), "p_value": float(p), "n_a": int(is_a.sum()),
            "n_b": int((~is_a).sum()), "n_perm": n_perm, "alternative": alternative}


def logistic_regression(
    X: np.ndarray,
    y: np.ndarray,
    names: list[str],
    cluster: np.ndarray | None = None,
    ridge: float = 1e-6,
    max_iter: int = 100,
) -> dict:
    """Newton-Raphson logistic regression with an intercept prepended.

    Standard errors are cluster-robust (sandwich, CR1) when `cluster` is given:
    a universal feature can appear in several languages, so rows are not
    independent. A tiny ridge keeps the Hessian invertible; |beta| > 15 or no
    convergence flags (quasi-)separation, which is likely near the INT7 ceiling.
    """
    y = np.asarray(y, float)
    if len(y) == 0:
        return {"status": "empty", "n": 0, "n_events": 0}
    if y.min() == y.max():
        return {"status": "no_outcome_variation", "n": int(len(y)), "n_events": int(y.sum())}
    const = [n for n, col in zip(names, np.asarray(X).T) if np.ptp(col) == 0]
    if const:
        return {"status": "constant_predictor", "constant": const, "n": int(len(y)), "n_events": int(y.sum())}
    A = np.column_stack([np.ones(len(y)), X])
    pen = np.full(A.shape[1], ridge)
    pen[0] = 0.0
    beta = np.zeros(A.shape[1])
    converged = False
    for _ in range(max_iter):
        p = expit(A @ beta)
        H = (A * (p * (1 - p))[:, None]).T @ A + np.diag(pen)
        step = np.linalg.solve(H, A.T @ (y - p) - pen * beta)
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            converged = True
            break
    p = expit(A @ beta)
    H = (A * (p * (1 - p))[:, None]).T @ A + np.diag(pen)
    Hinv = np.linalg.inv(H)
    if cluster is None:
        cov = Hinv
    else:
        _, cid = np.unique(cluster, return_inverse=True)
        G = cid.max() + 1
        S = np.zeros((G, A.shape[1]))
        np.add.at(S, cid, A * (y - p)[:, None])
        cov = Hinv @ (S.T @ S) @ Hinv * G / max(G - 1, 1)
    var = np.diag(cov)
    se = np.sqrt(np.where(var > 0, var, np.nan))  # <= 0 only under (quasi-)separation
    with np.errstate(invalid="ignore", divide="ignore"):
        pv = 2 * stats.norm.sf(np.abs(beta / se))
    coefs = {}
    for k, name in enumerate(["intercept", *names]):
        coefs[name] = {"coef": round(float(beta[k]), 5), "se": round(float(se[k]), 5),
                       "odds_ratio": round(float(np.exp(beta[k])), 5), "p_value": float(pv[k])}
    return {"status": "ok", "converged": converged, "separation_suspected": bool(np.abs(beta).max() > 15 or np.isnan(se).any() or not converged),
            "n": int(len(y)), "n_events": int(y.sum()),
            "n_clusters": None if cluster is None else int(len(np.unique(cluster))),
            "coefficients": coefs}


def holm_bonferroni(p_values: list[float], alpha: float = 0.05) -> list[dict]:
    """Step-down Holm-Bonferroni; once a hypothesis is retained, all larger
    p-values are retained too. Also returns Holm-adjusted p-values."""
    m = len(p_values)
    order = np.argsort(p_values, kind="stable")
    out = [None] * m
    still_rejecting, running_max = True, 0.0
    for rank, i in enumerate(order):
        p = p_values[i]
        thresh = alpha / (m - rank)
        still_rejecting = still_rejecting and p <= thresh
        running_max = max(running_max, min(1.0, (m - rank) * p))
        out[i] = {"rank": rank + 1, "raw_p": float(p), "holm_adjusted_p": float(running_max),
                  "adjusted_alpha": thresh, "significant": bool(still_rejecting)}
    return out


# ---------------------------------------------------------------------------
# Full analysis from saved per-unit arrays
# ---------------------------------------------------------------------------


def _round(x, k=3):
    return None if x is None or not np.isfinite(x) else round(float(x), k)


def analyze_matched_units(
    data: dict,
    confirmatory_bitwidths: tuple[int, ...] = (7, 6),
    h3_bitwidth: int = 6,
    primary_metric: str = "pearson_all",
    ts: float = 0.9,
    td: float = 0.5,
    n_perm: int = 10_000,
    min_pairs_per_lang: int = 5,
    seed: int = 0,
) -> dict:
    """Runs every RQ1/RQ2 analysis from the arrays the survival driver saves
    (see `save_units` in the driver for the keys).

    Confirmatory family (Holm, as pre-registered): H1/H2 = McNemar on primary-
    metric survival, selective vs matched universal at each confirmatory
    bitwidth; H3 = one-sided language-level permutation test that low-tier
    languages have a more negative median paired gap (selective - matched
    universal, primary metric) than high-tier ones, labels shuffled within
    script strata (Latin vs non-Latin).
    """
    langs = [str(l) for l in data["languages"]]
    tiers = np.array([str(t) for t in data["tiers"]])
    scripts = np.array([str(s) for s in data["scripts"]])
    bitwidths = [int(b) for b in data["bitwidths"]]
    sf, sl, uf = data["pair_sel_fid"], data["pair_lang_idx"], data["pair_univ_fid"]
    matched = uf >= 0
    sf, sl, uf = sf[matched], sl[matched], uf[matched]
    logcov = log_covariates(data["cov_rate"], data["cov_peak"], data["cov_mean"])
    cov_names = [f"log_{c}" for c in COVARIATES]

    sel_cov = np.column_stack([logcov[c][sl, sf] for c in COVARIATES])
    uni_cov = np.column_stack([logcov[c][sl, uf] for c in COVARIATES])
    all_sel = data["pair_sel_fid"], data["pair_lang_idx"]
    pool_cov = np.column_stack([logcov[c][data["eligible_univ"]] for c in COVARIATES])
    report = {
        "n_selective_units": int(len(matched)),
        "n_matched_pairs": int(matched.sum()),
        "n_unmatched": int((~matched).sum()),
        "n_distinct_universal_features": int(len(np.unique(uf))),
        "match_distance": {"median": _round(np.median(data["pair_distance"][matched]) if matched.any() else None, 4),
                           "p95": _round(np.quantile(data["pair_distance"][matched], 0.95) if matched.any() else None, 4)},
        "balance_smd": {
            "before_matching": standardized_mean_differences(
                np.column_stack([logcov[c][all_sel[1], all_sel[0]] for c in COVARIATES]), pool_cov, cov_names),
            "after_matching": standardized_mean_differences(sel_cov, uni_cov, cov_names),
        },
        "results_by_bitwidth": {},
    }

    # Full-pool regression rows: every selective unit + every eligible
    # universal (feature, language) unit; clustered on feature id.
    pool_l, pool_f = np.nonzero(data["eligible_univ"])
    full_l = np.concatenate([data["pair_lang_idx"], pool_l])
    full_f = np.concatenate([data["pair_sel_fid"], pool_f])
    full_sel = np.concatenate([np.ones(len(data["pair_sel_fid"])), np.zeros(len(pool_f))])

    def zcols(l, f):
        cols = np.column_stack([logcov[c][l, f] for c in COVARIATES])
        return (cols - pool_cov.mean(0)) / np.where(pool_cov.std(0) > 0, pool_cov.std(0), 1)

    reg_names = ["is_selective", *[f"z_{n}" for n in cov_names]]
    pair_l2 = np.concatenate([sl, sl])
    pair_f2 = np.concatenate([sf, uf])
    pair_sel2 = np.concatenate([np.ones(len(sf)), np.zeros(len(uf))])
    pair_cluster = np.concatenate([np.arange(len(sf)), np.arange(len(sf))])

    gaps_by_bw = {}
    for b in bitwidths:
        res = {"by_metric": {}, "by_resource_tier": {}, "by_language": {}, "logistic_regression": {}}
        for m in METRICS:
            M = data[f"INT{b}__{m}"]
            res["by_metric"][m] = paired_metric_contrast(M[sl, sf], M[sl, uf], ts, td)
            for name, (L, F, S, C) in {
                "matched_pairs": (pair_l2, pair_f2, pair_sel2, pair_cluster),
                "full_pool": (full_l, full_f, full_sel, full_f),
            }.items():
                y = M[L, F]
                ok = ~np.isnan(y)
                Xr = np.column_stack([S, zcols(L, F)])[ok]
                res["logistic_regression"].setdefault(m, {})[name] = logistic_regression(
                    Xr, (y[ok] > ts).astype(float), reg_names, cluster=C[ok])

        P = data[f"INT{b}__{primary_metric}"]
        rs, ru = P[sl, sf], P[sl, uf]
        for tier in ("high", "mid", "low"):
            t = tiers[sl] == tier
            if t.any():
                res["by_resource_tier"][tier] = {
                    m: paired_metric_contrast(data[f"INT{b}__{m}"][sl[t], sf[t]],
                                              data[f"INT{b}__{m}"][sl[t], uf[t]], ts, td) for m in METRICS}
        gaps = np.full(len(langs), np.nan)
        for li, lang in enumerate(langs):
            k = (sl == li) & ~np.isnan(rs) & ~np.isnan(ru)
            entry = {"tier": tiers[li], "script": scripts[li], "n_pairs": int(k.sum())}
            if k.any():
                entry.update({
                    "selective_survived_pct": round(100 * float((rs[k] > ts).mean()), 3),
                    "universal_survived_pct": round(100 * float((ru[k] > ts).mean()), 3),
                    "median_paired_gap": round(float(np.median(rs[k] - ru[k])), 5),
                })
                if k.sum() >= min_pairs_per_lang:
                    gaps[li] = np.median(rs[k] - ru[k])
            res["by_language"][lang] = entry
        gaps_by_bw[b] = gaps

        # Legacy keys read by the mid-submission figure / presentation code.
        prim = res["by_metric"][primary_metric]
        for key, side in (("selective_features", "selective"), ("quintile_matched_universal", "matched_universal")):
            s = prim.get(side, {"n": 0})
            res[key] = {"count": s["n"], "survived_pct": s.get("survived_pct"),
                        "degraded_pct": s.get("degraded_pct"), "damaged_pct": s.get("damaged_pct"),
                        "median_pearson_r": s.get("median")}
        report["results_by_bitwidth"][f"INT{b}"] = res

    # Confirmatory family.
    tests = []
    for b in confirmatory_bitwidths:
        prim = report["results_by_bitwidth"].get(f"INT{b}", {}).get("by_metric", {}).get(primary_metric, {})
        if "mcnemar_survival" in prim:
            tests.append({"name": f"H{len(tests) + 1} (INT{b}): selective vs matched universal survival "
                                  f"[{primary_metric} > {ts}, exact McNemar]",
                          "p_value": prim["mcnemar_survival"]["p_value"],
                          "effect": {"survival_gap_pct": prim["survival_gap_pct"], **prim["mcnemar_survival"]}})
    tier_test = None
    if h3_bitwidth in gaps_by_bw:
        g = gaps_by_bw[h3_bitwidth]
        keep = ~np.isnan(g) & np.isin(tiers, ["low", "high"])
        n_supported = int((~np.isnan(g)).sum())
        tier_test = stratified_permutation_test(
            g[keep], tiers[keep] == "low", strata=(scripts[keep] == "Latin").astype(int),
            n_perm=n_perm, alternative="less", seed=seed)
        tier_test.update({
            "languages_with_min_pairs": n_supported,
            "min_pairs_per_lang": min_pairs_per_lang,
            # Pre-registration: < 20 supported languages demotes P2 to exploratory.
            "demoted_to_exploratory": n_supported < 20,
        })
        if not np.isnan(tier_test["p_value"]):
            tests.append({"name": f"H3 (INT{h3_bitwidth}): low < high tier median paired gap "
                                  f"[language-level permutation, script-stratified]",
                          "p_value": tier_test["p_value"], "effect": tier_test})
    for t, h in zip(tests, holm_bonferroni([t["p_value"] for t in tests])):
        t["holm"] = h
    report["confirmatory"] = {"primary_metric": primary_metric, "survival_threshold": ts, "tests": tests}
    return report
