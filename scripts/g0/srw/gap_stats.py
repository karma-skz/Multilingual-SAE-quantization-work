"""SRW WP0: the share of the quantization loss gap recovered by a restoration configuration, with the statistics of spec 2.4.

The arithmetic is the one of `phase1_func_analysis.rescue_effect` and `analyse` (the existing 10.8 / -4.4 / 41.4 % numbers), built from the same helpers (`pooled`, `_boot`, `_ci`, `draws`) so that the
results are identical, not merely close:
  gap_l      = sum_i [NLL^q_none(i) - NLL^FP_none(i)] / sum_i N_i
  rec_l(c)   = sum_i [NLL^q_none(i) - NLL^q_c(i)] / sum_i N_i          (negative: the edit made the quantized model worse)
  share_l(c) = rec_l(c) / gap_l, defined only if the 2.5 % percentile of the bootstrap distribution of gap_l exceeds `min_gap` (0.02 nats per token)
  macro(c)   = mean of share_l(c) over the defined languages; the same sentence-position draws serve every language, state and configuration (a draw resamples whole translations).
Pure numpy; the Run objects come from `phase1_func_analysis.Run` (item files in the `func_lm_eval` format)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import phase1_func_analysis as fa  # noqa: E402
from srw import e1_amplification as e1  # noqa: E402

MIN_GAP = 0.02
N_BOOT = 2000


def _names(config, code):
    """Configuration name(s) for a language: a string (with an optional `{code}` placeholder) or a list of them (their per-sentence recovered amounts are averaged, as the control draws of rescue_effect)."""
    cfgs = [config] if isinstance(config, str) else list(config)
    if not cfgs:
        raise ValueError("an empty list of configurations")
    return [c.replace("{code}", code) for c in cfgs]


def _n_sent(run):
    return len(next(iter(run.ids.values())))


def _macro(per_language, defined):
    """Identical to `phase1_func_analysis.analyse`'s macro_fraction: mean of the points and of the per-language bootstrap samples."""
    if not defined:
        return None
    s = np.mean([per_language[c]["share"]["samples"] for c in defined], axis=0)
    lo, hi = fa._ci(s)
    return {"point": float(np.mean([per_language[c]["share"]["point"] for c in defined])), "lo": lo, "hi": hi, "samples": s, "n_languages": len(defined)}


def share_table(run_q, run_fp, config, languages=None, D=None, min_gap=MIN_GAP, n_boot=N_BOOT, seed=0):
    """-> {"languages": {code: {"gap": {point, samples}, "rec": {point, samples}, "share": {point, lo, hi, samples} | None}}, "defined": [codes with a share], "macro": {...} | None, "D": draws, "config": config, "min_gap": ...}.
    run_q: the quantized run, run_fp: the full-precision run (their `none` items define the gap). D: bootstrap draws [B, n] (default `draws(n, 2000, 0)` as in `analyse`); pass the same D to every table that is to be contrasted."""
    languages = list(languages) if languages is not None else [c for c in run_q.languages if all(run_q.has(c, n) for n in _names(config, c))]
    if D is None:
        D = fa.draws(_n_sent(run_fp), n_boot, seed)
    per = {}
    for code in languages:
        names = _names(config, code)
        missing = [n for n in names if not run_q.has(code, n)]
        if missing:
            raise KeyError(f"{run_q.label}: {code} lacks configuration(s) {missing}")
        nll_b, nt = run_q.base(code)
        nll_fp, nt_fp = run_fp.base(code)
        if not np.array_equal(nt, nt_fp):
            raise ValueError(f"{code}: the token counts of the quantized and the full-precision baselines differ (not the same sentences)")
        gap_i = nll_b - nll_fp
        gap = {"point": fa.pooled(gap_i, nt), "samples": fa._boot(gap_i, nt, D)}
        arrs = [-run_q.delta(code, n)[0] for n in names]
        arr = arrs[0] if len(arrs) == 1 else np.mean(arrs, axis=0)
        rec = {"point": fa.pooled(arr, nt), "samples": fa._boot(arr, nt, D)}
        if fa._ci(gap["samples"])[0] > min_gap:
            s = rec["samples"] / gap["samples"]
            lo, hi = fa._ci(s)
            share = {"point": rec["point"] / gap["point"], "lo": lo, "hi": hi, "samples": s}
        else:
            share = None
        per[code] = {"gap": gap, "rec": rec, "share": share}
    defined = [c for c in languages if per[c]["share"] is not None]
    return {"languages": per, "defined": defined, "macro": _macro(per, defined), "D": D, "config": config, "min_gap": min_gap}


def cluster_ci(table, B=N_BOOT, seed=1, level=0.95):
    """Language-cluster interval of the macro share: resample the defined languages with replacement (B draws, seed 1) and average their point shares. None when no language has a share."""
    defined = table["defined"]
    if not defined:
        return None
    pts = np.array([table["languages"][c]["share"]["point"] for c in defined], dtype=np.float64)
    rng = np.random.default_rng(seed)
    k = len(pts)
    samples = np.array([pts[rng.integers(0, k, k)].mean() for _ in range(B)])
    lo, hi = e1.pct_ci(samples, level)
    return {"point": float(pts.mean()), "lo": lo, "hi": hi, "samples": samples, "n_languages": k}


def _check_paired(*tables):
    t0 = tables[0]
    for t in tables[1:]:
        if t["defined"] != t0["defined"]:
            raise ValueError("the tables cover different languages; a paired contrast needs the same defined languages")
        if t["D"] is not t0["D"] and not np.array_equal(t["D"], t0["D"]):
            raise ValueError("the tables use different bootstrap draws; a paired contrast needs the same draws")
    if t0["macro"] is None:
        raise ValueError("no language has a defined share")


def _summ(point, samples):
    lo, hi = e1.pct_ci(samples)
    return {"point": float(point), "lo": lo, "hi": hi, "p": e1.boot_p_two_sided(samples, 0.0), "samples": samples}


def contrast(t1, t2):
    """Paired contrast macro(c1) - macro(c2) on the same draws: point, percentile CI, two-sided bootstrap p-value against 0."""
    _check_paired(t1, t2)
    m1, m2 = t1["macro"], t2["macro"]
    return _summ(m1["point"] - m2["point"], m1["samples"] - m2["samples"])


def interaction(t_whole, t_a, t_b):
    """Non-additivity of a split c = c_a + c_b: I = macro(c) - macro(c_a) - macro(c_b), on paired draws."""
    _check_paired(t_whole, t_a, t_b)
    m, a, b = t_whole["macro"], t_a["macro"], t_b["macro"]
    return _summ(m["point"] - a["point"] - b["point"], m["samples"] - a["samples"] - b["samples"])


def holm_adjust(pvals):
    """Holm step-down adjusted p-values in the input order (monotone, capped at 1); `adjusted <= alpha` is exactly `e1_amplification.holm(p, alpha)`."""
    p = np.asarray(pvals, dtype=np.float64)
    m = p.size
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def holm_family(family, alpha=0.05):
    """{name: contrast dict with "p"} -> copies with "p_holm" and "reject" added (one pre-declared family, spec 2.6)."""
    names = list(family)
    adj = holm_adjust([family[n]["p"] for n in names])
    rej = e1.holm([family[n]["p"] for n in names], alpha)
    return {n: {**family[n], "p_holm": float(a), "reject": bool(r)} for n, a, r in zip(names, adj, rej)}
