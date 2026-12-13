"""SRW experiment E1, stages 1-2 (CPU): what kind of amplification is the INT4 increase in excess harm?

Excess harm of a sentence (nats) = NLL(zero-ablate the language's K64 group) - mean NLL(its activity-matched control draws), at one precision; the unedited
baseline cancels. Per-language E = sum over sentences / sum of tokens (nats per token), as in phase1_func_analysis.functional_effect. "fp" = full precision,
"q" = the quantized state (GPTQ INT4 here). Pure numpy/scipy/pandas; the runner (run_e1_amplification.py) loads the .pt item files."""
import numpy as np
import pandas as pd
from scipy import stats

METRICS = ("E_fp", "E_q", "dE", "ratio", "L_fp", "L_q", "gap", "nE_fp", "nE_q", "dnE", "nratio", "gap_share")


# ---------------------------------------------------------------- basics
def sentence_excess(nll_group, nll_ctrls):
    """Per-sentence excess harm (nats): group-ablation NLL minus the mean NLL over control draws (rows of nll_ctrls)."""
    return np.asarray(nll_group, dtype=np.float64) - np.mean(np.asarray(nll_ctrls, dtype=np.float64), axis=0)


def pooled(x, ntok, idx=None):
    """Ratio of sums (nats per token); with idx of shape (B, n) one value per bootstrap row."""
    x = np.asarray(x, dtype=np.float64); ntok = np.asarray(ntok, dtype=np.float64)
    if idx is None:
        return float(x.sum() / ntok.sum())
    return x[idx].sum(-1) / ntok[idx].sum(-1)


def draws(n, B, seed):
    return np.random.default_rng(seed).integers(0, n, size=(B, n))


def pct_ci(samples, level=0.95):
    a = (1.0 - level) * 50.0
    s = np.asarray(samples, dtype=np.float64)
    s = s[np.isfinite(s)]
    if s.size == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(s, [a, 100.0 - a])
    return float(lo), float(hi)


def boot_p_two_sided(samples, null=0.0):
    """Two-sided bootstrap p-value for 'statistic = null': 2 x the smaller tail share, with the +1 correction."""
    s = np.asarray(samples, dtype=np.float64)
    B = s.size
    lo = (1 + np.sum(s <= null)) / (B + 1); hi = (1 + np.sum(s >= null)) / (B + 1)
    return float(min(1.0, 2.0 * min(lo, hi)))


def holm(pvals, alpha=0.05):
    """Holm step-down: boolean rejections in the input order."""
    p = np.asarray(pvals, dtype=np.float64)
    m = p.size
    order = np.argsort(p)
    rej = np.zeros(m, dtype=bool)
    for k, i in enumerate(order):
        if p[i] <= alpha / (m - k):
            rej[i] = True
        else:
            break
    return rej


def spearman_rows(x, y):
    """Spearman correlation per row of two (R, L) arrays (average ranks for ties)."""
    x = np.atleast_2d(x); y = np.atleast_2d(y)
    rx = stats.rankdata(x, axis=-1); ry = stats.rankdata(y, axis=-1)
    rx = rx - rx.mean(-1, keepdims=True); ry = ry - ry.mean(-1, keepdims=True)
    den = np.sqrt((rx ** 2).sum(-1) * (ry ** 2).sum(-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (rx * ry).sum(-1) / den


def split_halves(n, R, seed):
    """R random partitions of range(n) into two disjoint halves (A, B)."""
    rng = np.random.default_rng(seed)
    A, B = [], []
    for _ in range(R):
        p = rng.permutation(n)
        A.append(np.sort(p[: n // 2])); B.append(np.sort(p[n // 2:]))
    return A, B


# ---------------------------------------------------------------- per-language data
def prepare(raw):
    """raw = {"ntok", "fp": {"none", "group", "ctrls" (k, n)}, "q": {...}} (per-sentence NLL sums) -> derived per-sentence arrays."""
    nt = np.asarray(raw["ntok"], dtype=np.int64)
    out = {"ntok": nt}
    for s in ("fp", "q"):
        st = raw[s]
        ctrls = np.asarray(st["ctrls"], dtype=np.float64)
        out[f"d_{s}"] = sentence_excess(st["group"], ctrls)
        out[f"base_{s}"] = np.asarray(st["none"], dtype=np.float64)
        out[f"d_{s}_ctrl"] = np.asarray(st["group"], dtype=np.float64)[None, :] - ctrls       # excess against each control draw
    return out


def language_metrics(P, idx=None):
    """All language-level metrics (nats per token; vectorised over bootstrap rows when idx is (B, n))."""
    nt = P["ntok"]
    E_fp = pooled(P["d_fp"], nt, idx); E_q = pooled(P["d_q"], nt, idx)
    L_fp = pooled(P["base_fp"], nt, idx); L_q = pooled(P["base_q"], nt, idx)
    with np.errstate(divide="ignore", invalid="ignore"):
        m = {"E_fp": E_fp, "E_q": E_q, "dE": E_q - E_fp, "ratio": np.divide(E_q, E_fp), "L_fp": L_fp, "L_q": L_q, "gap": L_q - L_fp,
             "nE_fp": np.divide(E_fp, L_fp), "nE_q": np.divide(E_q, L_q)}
        m["dnE"] = m["nE_q"] - m["nE_fp"]; m["nratio"] = np.divide(m["nE_q"], m["nE_fp"]); m["gap_share"] = np.divide(m["dE"], m["gap"])
    return {k: (float(v) if idx is None else v) for k, v in m.items()}


def language_table(data, n_boot=2000, seed=0, level=0.95, alpha=0.05):
    """data = {lang: raw}. Sentence bootstrap: the same resampled positions for every language and both precisions (paired; FLORES ids are aligned).
    Returns (DataFrame one row per language with point / lo / hi of every metric, p and Holm flags for dE; {lang: {metric: samples}})."""
    P = {c: prepare(r) for c, r in data.items()}
    ns = {len(p["ntok"]) for p in P.values()}
    if len(ns) != 1:
        raise ValueError("languages must have the same number of aligned sentence positions")
    D = draws(ns.pop(), n_boot, seed)
    rows, samples = [], {}
    for c, p in P.items():
        pt = language_metrics(p); sm = language_metrics(p, D)
        samples[c] = sm
        row = {"language": c}
        for k in METRICS:
            lo, hi = pct_ci(sm[k], level)
            row[k] = pt[k]; row[f"{k}_lo"] = lo; row[f"{k}_hi"] = hi
        row["p_dE"] = boot_p_two_sided(sm["dE"])
        row["p_dnE"] = boot_p_two_sided(sm["dnE"])
        rows.append(row)
    tab = pd.DataFrame(rows)
    tab["holm_dE"] = holm(tab["p_dE"].values, alpha); tab["holm_dE_pos"] = tab["holm_dE"] & (tab["dE"] > 0)
    tab["holm_dnE"] = holm(tab["p_dnE"].values, alpha); tab["holm_dnE_pos"] = tab["holm_dnE"] & (tab["dnE"] > 0)
    tab["ci_dE_excl0_pos"] = tab["dE_lo"] > 0
    return tab, samples


# ---------------------------------------------------------------- aggregates over languages
AGG = {
    "median_ratio": lambda m: np.median(m["ratio"], -1),
    "mean_ratio": lambda m: np.mean(m["ratio"], -1),
    "median_dE": lambda m: np.median(m["dE"], -1),
    "mean_dE": lambda m: np.mean(m["dE"], -1),
    "n_dE_positive": lambda m: np.sum(m["dE"] > 0, -1),
    "median_nratio": lambda m: np.median(m["nratio"], -1),
    "median_dnE": lambda m: np.median(m["dnE"], -1),
    "median_gap_share": lambda m: np.median(m["gap_share"], -1),
    "mean_gap_share": lambda m: np.mean(m["gap_share"], -1),
    "median_gap": lambda m: np.median(m["gap"], -1),
}


def aggregate(tab, samples, seed=0, n_boot=None, level=0.95):
    """Statistics over languages with three intervals: sentence bootstrap (languages fixed), language-cluster bootstrap (point values, languages resampled)
    and two-stage (languages resampled, each language's values from the same sentence-bootstrap row)."""
    langs = list(tab["language"])
    S = {k: np.stack([samples[c][k] for c in langs], axis=1) for k in METRICS}           # (B, L)
    Bs = S["dE"].shape[0]; B = n_boot or Bs; L = len(langs)
    pts = {k: tab[k].values for k in METRICS}
    li = np.random.default_rng(seed + 1).integers(0, L, size=(B, L))
    rows_b = np.arange(B) % Bs
    lang_res = {k: v[li] for k, v in pts.items()}
    two = {k: S[k][rows_b[:, None], li] for k in METRICS}
    out = []
    for name, f in AGG.items():
        r = {"statistic": name, "point": float(f(pts))}
        for kind, M in (("sent", S), ("lang", lang_res), ("two_stage", two)):
            r[f"{kind}_lo"], r[f"{kind}_hi"] = pct_ci(f(M), level)
        out.append(r)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- additive vs multiplicative
def _ols(x, y):
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    b = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)
    return float(y.mean() - b * x.mean()), float(b)


def shape_tests(efp, eq):
    """Language-level shape of the change E_q vs E_fp.
    Multiplicative (E_q = r E_fp): OLS intercept 0, log-log slope 1, rho(dE, E_fp) = +1, rho(ratio, E_fp) ~ 0.
    Additive (E_q = E_fp + c): OLS slope 1 with intercept c, log-log slope < 1, rho(dE, E_fp) ~ 0, rho(ratio, E_fp) = -1.
    err_* = median |log(E_q / prediction)| of the one-parameter fits (c = median dE, r = median ratio)."""
    efp = np.asarray(efp, dtype=np.float64); eq = np.asarray(eq, dtype=np.float64)
    out = {}
    out["ols_intercept"], out["ols_slope"] = _ols(efp, eq)
    keep = efp < efp.max()
    out["ols_intercept_ex_max"], out["ols_slope_ex_max"] = _ols(efp[keep], eq[keep])
    ts = stats.theilslopes(eq, efp)
    out["theil_slope"], out["theil_intercept"] = float(ts[0]), float(ts[1])
    pos = (efp > 0) & (eq > 0)
    out["loglog_intercept"], out["loglog_slope"] = _ols(np.log(efp[pos]), np.log(eq[pos]))
    out["rho_ratio_efp"] = float(spearman_rows(eq / efp, efp)[0])
    out["rho_dE_efp"] = float(spearman_rows(eq - efp, efp)[0])
    c = float(np.median(eq - efp)); r = float(np.median(eq / efp))
    out["c_add"], out["r_mult"] = c, r
    with np.errstate(divide="ignore", invalid="ignore"):
        ea = np.abs(np.log(eq / (efp + c))); em = np.abs(np.log(eq / (r * efp)))
    out["err_additive"] = float(np.nanmedian(ea)); out["err_multiplicative"] = float(np.nanmedian(em))
    return out


def corr_null(efp, noise_fp, noise_q, model, param):
    """Simulated rho(ratio, E_fp) and rho(dE, E_fp) under a pure model with measurement noise: truth E_fp = efp, E_q = param * efp ('mult') or efp + param ('add');
    noise_fp / noise_q are (R, L) paired, centred sentence-bootstrap deviations (so their correlation across precisions is kept)."""
    efp = np.asarray(efp, dtype=np.float64)
    tq = param * efp if model == "mult" else efp + param
    fp = efp[None, :] + noise_fp; q = tq[None, :] + noise_q
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"rho_ratio_efp": spearman_rows(q / fp, fp), "rho_dE_efp": spearman_rows(q - fp, fp)}


def perm_shape_null(efp, eq, R, seed):
    """Heterogeneity-aware permutation nulls (language-specific sizes allowed, but unrelated to E_fp):
    add_het: E_q = E_fp + dE_perm (observed increases shuffled across languages) -> null of rho(ratio, E_fp);
    mult_het: E_q = r_perm E_fp (observed ratios shuffled across languages) -> null of rho(dE, E_fp)."""
    efp = np.asarray(efp, dtype=np.float64); eq = np.asarray(eq, dtype=np.float64)
    rng = np.random.default_rng(seed)
    dE = eq - efp; r = eq / efp
    pdE = np.stack([rng.permutation(dE) for _ in range(R)]); pr = np.stack([rng.permutation(r) for _ in range(R)])
    X = np.tile(efp, (R, 1))
    return {"add_het_rho_ratio_efp": spearman_rows((efp + pdE) / efp, X), "mult_het_rho_dE_efp": spearman_rows((pr - 1.0) * efp, X)}


# ---------------------------------------------------------------- sentence level
def _per_tok(P):
    nt = P["ntok"].astype(np.float64)
    return {"e_fp": P["d_fp"] / nt, "e_q": P["d_q"] / nt, "b_fp": P["base_fp"] / nt, "b_q": P["base_q"] / nt}


def _top_share(dd, key, frac=0.1):
    tot = dd.sum()
    if not tot > 0:
        return float("nan")
    k = max(1, int(round(frac * dd.size)))
    top = np.argsort(-key, kind="stable")[:k]
    return float(dd[top].sum() / tot)


def sentence_summary_one(P, trim=0.05, frac=0.1):
    """Sentence-level description of one language's change in excess harm.
    share_pos: share of sentences whose per-token excess harm increases; top10_*_share: share of the language's net increase (nats) from the top `frac` sentences
    ranked by FP baseline loss / quantized baseline loss / quantization damage (all per token); dE_trim5: pooled increase after dropping the `trim` share of
    sentences with the largest |increase|; n_for_half: fewest sentences (largest increases first) whose sum reaches half the net increase."""
    t = _per_tok(P); nt = P["ntok"].astype(np.float64)
    de = t["e_q"] - t["e_fp"]; dd = P["d_q"] - P["d_fp"]; dbase = t["b_q"] - t["b_fp"]
    n = dd.size
    out = {"n": n, "share_pos": float(np.mean(de > 0)), "share_pos_tok": float(nt[de > 0].sum() / nt.sum()), "median_de": float(np.median(de)),
           "dE": float(dd.sum() / nt.sum())}
    out["top10_basefp_share"] = _top_share(dd, t["b_fp"], frac)
    out["top10_baseq_share"] = _top_share(dd, t["b_q"], frac)
    out["top10_dbase_share"] = _top_share(dd, dbase, frac)
    out["tok_share_top10_basefp"] = float(nt[np.argsort(-t["b_fp"], kind="stable")[: max(1, int(round(frac * n)))]].sum() / nt.sum())
    k = int(round(trim * n))
    keep = np.argsort(-np.abs(dd), kind="stable")[k:]
    out["dE_trim5"] = float(dd[keep].sum() / nt[keep].sum())
    tot = dd.sum()
    if tot > 0:
        cs = np.cumsum(np.sort(dd)[::-1])
        out["n_for_half"] = int(np.argmax(cs >= 0.5 * tot) + 1)
    else:
        out["n_for_half"] = float("nan")
    out["rho_de_dbase"] = float(spearman_rows(de, dbase)[0])
    out["rho_de_basefp"] = float(spearman_rows(de, t["b_fp"])[0])
    out["rho_de_baseq"] = float(spearman_rows(de, t["b_q"])[0])
    return out


def quartiles_one(P, by="dbase"):
    """Pooled E_fp, E_q, dE and ratio within quartiles of sentences ranked by `by` (dbase = quantization damage per token, base_fp, base_q)."""
    t = _per_tok(P); nt = P["ntok"]
    key = {"dbase": t["b_q"] - t["b_fp"], "base_fp": t["b_fp"], "base_q": t["b_q"]}[by]
    out = []
    for qi, idx in enumerate(np.array_split(np.argsort(key, kind="stable"), 4)):
        efp = pooled(P["d_fp"][idx], nt[idx]); eq = pooled(P["d_q"][idx], nt[idx])
        out.append({"quartile": qi + 1, "n": len(idx), "mean_key": float(key[idx].mean()), "E_fp": efp, "E_q": eq, "dE": eq - efp,
                    "ratio": eq / efp if efp != 0 else float("nan")})
    return out


def control_split_agreement(P):
    """Spearman agreement of per-sentence change in excess harm computed against control draw 0 vs against the mean of the other draws
    (how much the sentence-level signal depends on which controls were drawn; both share the group term, so this is an upper bound on reliability)."""
    nt = P["ntok"].astype(np.float64)
    a = (P["d_q_ctrl"][0] - P["d_fp_ctrl"][0]) / nt
    b = (P["d_q_ctrl"][1:].mean(0) - P["d_fp_ctrl"][1:].mean(0)) / nt
    return float(spearman_rows(a, b)[0])


def control_draw_dE(P):
    """dE (nats per token) computed against each control draw separately; their spread / sqrt(k) estimates the control-sampling SE that the
    sentence bootstrap (which holds the drawn controls fixed) leaves out."""
    nt = P["ntok"].sum()
    return (P["d_q_ctrl"].sum(1) - P["d_fp_ctrl"].sum(1)) / nt


def control_draw_E(P):
    """(E_fp, E_q) per control draw (nats per token), each against that draw alone; their means over draws are the pooled E_fp, E_q."""
    nt = P["ntok"].sum()
    return P["d_fp_ctrl"].sum(1) / nt, P["d_q_ctrl"].sum(1) / nt


def total_se(boot_samples, draw_values):
    """SE combining the sentence-bootstrap SD (controls fixed) with the control-draw sampling SE (SD over the k draws / sqrt(k))."""
    d = np.asarray(draw_values, dtype=np.float64)
    s_b = float(np.std(np.asarray(boot_samples, dtype=np.float64), ddof=1))
    s_c = float(np.std(d, ddof=1) / np.sqrt(d.size)) if d.size > 1 else 0.0
    return float(np.sqrt(s_b ** 2 + s_c ** 2)), s_b, s_c


def perm_null_median_rho(xs, ys, R, seed):
    """Null of the median over languages of within-language Spearman rho(x, y), shuffling y within each language."""
    rng = np.random.default_rng(seed)
    out = np.empty(R)
    for r in range(R):
        out[r] = np.median([spearman_rows(x, rng.permutation(y))[0] for x, y in zip(xs, ys)])
    return out
