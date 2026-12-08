"""SRW Q1, cross-language FVU analysis (CPU, existing data; spec 3.5 'Cross-language', exploratory).

Per language l (27 FLORES languages, one GPTQ INT4/INT6 state): restoration shares from `analysis_gptq_rescue/rescue.csv`
(`fraction` of the FP-to-quantized gap restored by `full` = whole residual, `all` = all SAE features, `error` = SAE error term),
the interaction I_l = share(full) - share(all) - share(error), against FP FVU_l, tokens per sentence T_l and rms residual norm N_l.
Spearman rho, partial Spearman (rank residuals), language-cluster bootstrap CIs, and a collinearity report (VIF on ranks).
Pure numpy/scipy/pandas; the runner loads the CSVs and the .pt item file (only `ntok`)."""
import numpy as np
import pandas as pd
from scipy import stats

PREDICTORS = ("fvu", "tok_per_sent", "rms_norm")
OUTCOMES = ("share_full", "share_all", "share_error", "I_interaction")
VIF_LIMIT = 10.0


def _rank(x):
    return stats.rankdata(np.asarray(x, dtype=np.float64))


def spearman(x, y):
    x = _rank(x); y = _rank(y)
    if x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _resid(y, Z):
    """Residual of y after OLS on Z (with intercept)."""
    A = np.column_stack([np.ones(len(y))] + [np.asarray(z, dtype=np.float64) for z in Z])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ beta


def partial_spearman(x, y, controls):
    """Pearson correlation of the residuals of rank(x) and rank(y) after regressing out the ranks of the controls."""
    if not len(controls):
        return spearman(x, y)
    Z = [_rank(c) for c in controls]
    rx = _resid(_rank(x), Z); ry = _resid(_rank(y), Z)
    if rx.std() < 1e-12 or ry.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def vif_table(df):
    """VIF per predictor, computed on ranks (the analysis is rank-based): 1 / (1 - R^2) of the predictor on the others."""
    cols = list(df.columns)
    R = np.column_stack([_rank(df[c]) for c in cols])
    out = []
    for j, c in enumerate(cols):
        others = [R[:, k] for k in range(len(cols)) if k != j]
        res = _resid(R[:, j], others)
        r2 = 1.0 - res.var() / R[:, j].var()
        out.append({"predictor": c, "vif": float(1.0 / max(1.0 - r2, 1e-12))})
    return pd.DataFrame(out)


def identifiable(vif, limit=VIF_LIMIT):
    return bool((vif["vif"] < limit).all())


def cluster_boot(df, xcol, ycol, controls, B=2000, seed=4, level=0.95):
    """Language-cluster bootstrap (resample languages with replacement) of the (partial) Spearman correlation; rows with NaN dropped."""
    d = df[[xcol, ycol] + list(controls)].dropna()
    n = len(d)
    arr = d.to_numpy(dtype=np.float64)
    point = partial_spearman(arr[:, 0], arr[:, 1], [arr[:, 2 + k] for k in range(len(controls))])
    idx = np.random.default_rng(seed).integers(0, n, size=(B, n))
    s = np.empty(B)
    for b in range(B):
        a = arr[idx[b]]
        s[b] = partial_spearman(a[:, 0], a[:, 1], [a[:, 2 + k] for k in range(len(controls))])
    s = s[np.isfinite(s)]
    a_ = (1.0 - level) * 50.0
    lo, hi = (np.percentile(s, [a_, 100.0 - a_]) if s.size else (np.nan, np.nan))
    return {"n": int(n), "point": float(point), "lo": float(lo), "hi": float(hi), "n_valid_boot": int(s.size)}


def build_table(fid, rescue, tok_per_sent, precision):
    """One row per language: FP fidelity (fvu, rms_norm), tokens per sentence, restoration shares at `precision`, interaction."""
    f = fid[fid["precision"] == "FP"].set_index("language")
    r = rescue[rescue["precision"] == precision]
    sh = r.pivot(index="language", columns="part", values="fraction")
    gap = r.drop_duplicates("language").set_index("language")["gap"]
    t = pd.DataFrame(index=f.index)
    t["fvu"] = f["fvu"]; t["rms_norm"] = f["rms_norm"]; t["l0"] = f["l0"]
    t["tok_per_sent"] = pd.Series(tok_per_sent)
    t["gap"] = gap
    for part in ("full", "all", "error"):
        t["share_" + part] = sh[part]
    t["I_interaction"] = t["share_full"] - t["share_all"] - t["share_error"]
    return t.reset_index().rename(columns={"index": "language"})


def analyse(tab, B=2000, seed=4):
    """Rows: outcome x {alone, controlling T and N} with point and CI; predictor correlation matrix and VIFs."""
    rows = []
    for out in OUTCOMES:
        for pred in PREDICTORS:
            others = [p for p in PREDICTORS if p != pred]
            for kind, ctrl in (("spearman", []), ("partial", others)):
                r = cluster_boot(tab, pred, out, ctrl, B=B, seed=seed)
                rows.append({"outcome": out, "predictor": pred, "kind": kind, **r})
    corr = tab[list(PREDICTORS)].corr(method="spearman")
    vif = vif_table(tab[list(PREDICTORS)])
    return pd.DataFrame(rows), corr, vif


# ---------------------------------------------------------------- runner
def tokens_per_sentence(items_pt, languages=None):
    """Mean `ntok` of the unedited (`<lang>|none`) items per language from a func_lm_eval_*.pt file."""
    import torch
    d = torch.load(items_pt, weights_only=False, map_location="cpu")
    out = {}
    for k, v in d["items"].items():
        if k.endswith("|none") and (languages is None or k.split("|")[0] in languages):
            out[k.split("|")[0]] = float(v["ntok"].double().mean())
    return out


def _f(x, nd=2):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def _md(df, cols, nd=3):
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(_f(r[c], nd) if isinstance(r[c], (float, np.floating)) else str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def verdict(res, vif, corr, prec):
    ok = identifiable(vif)
    get = lambda o, p, k: res[(res.outcome == o) & (res.predictor == p) & (res.kind == k)].iloc[0]
    a = get("I_interaction", "fvu", "spearman"); b = get("I_interaction", "fvu", "partial")
    maxv = vif["vif"].max(); worst = vif.loc[vif["vif"].idxmax(), "predictor"]
    s = [f"**Exploratory (the rho of about 0.93 was seen before this analysis was specified).** At {prec}, across {a['n']} languages, the Spearman correlation between "
         f"FP FVU and the interaction I = share(full) - share(all) - share(error) is {a['point']:.2f} (95 % language-cluster CI {a['lo']:.2f} to {a['hi']:.2f})."]
    s.append(f"The three predictors are {'identifiable' if ok else 'NOT separable'} across languages: the largest VIF is {maxv:.1f} ({worst}); limit {VIF_LIMIT:.0f}.")
    if ok:
        s.append(f"Controlling tokens per sentence and rms norm, the partial rho for FVU is {b['point']:.2f} (CI {b['lo']:.2f} to {b['hi']:.2f}). "
                 + ("The CI excludes 0." if (b['lo'] > 0 or b['hi'] < 0) else "The CI includes 0, so FVU is not shown to matter beyond the controls."))
    else:
        s.append(f"Per the pre-specified rule the partial correlations are therefore **not identifiable across languages** (they are tabulated below for transparency only; "
                 f"the nominal partial rho for FVU is {b['point']:.2f}, CI {b['lo']:.2f} to {b['hi']:.2f}). The across-language correlation cannot be attributed to SAE reconstruction quality "
                 "rather than to fertility or residual norm; only the within-language test (needs job J1) can separate them.")
    return "\n\n".join(s)


def main(argv=None):
    import argparse
    from pathlib import Path
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    base = Path("/home/karma/Documents/ANLP/project/transfer_runs/func_inputs")
    ap.add_argument("--fidelity", default=str(base / "analysis_gptq_rescue/fidelity.csv"))
    ap.add_argument("--rescue", default=str(base / "analysis_gptq_rescue/rescue.csv"))
    ap.add_argument("--items", default=str(base / "gptq_rescue/func_lm_eval_INT4.pt"), help="item file with per-sentence ntok")
    ap.add_argument("--out", default="out/srw/q1_fvu")
    ap.add_argument("--precisions", nargs="+", default=["INT4", "INT6"])
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=4)
    a = ap.parse_args(argv)
    import hashlib
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fid = pd.read_csv(a.fidelity); resc = pd.read_csv(a.rescue)
    tps = tokens_per_sentence(a.items)
    f0 = fid[fid["precision"] == "FP"].set_index("language")
    nsent = 300  # sentences per language in the item files
    tok_check = float(max(abs(tps[l] * nsent - f0.loc[l, "rows"]) for l in f0.index))
    tabs, ress, secs = [], [], []
    for prec in a.precisions:
        tab = build_table(fid, resc, tps, prec)
        if int(tab["I_interaction"].notna().sum()) < 5:
            tab.insert(0, "state", prec); tabs.append(tab)
            secs.append(f"## {prec}\n\nNot analysed: fewer than 5 languages have a restoration share at {prec} "
                        f"({int(tab['I_interaction'].notna().sum())} of {len(tab)}; the source withholds the share when the gap's 95 % lower bound is <= 0.02). Raw table in `cross_language.csv`.\n")
            continue
        res, corr, vif = analyse(tab, B=a.boot, seed=a.seed)
        tab.insert(0, "state", prec); res.insert(0, "state", prec)
        tabs.append(tab); ress.append(res)
        n_nan = int(tab["I_interaction"].isna().sum())
        sec = [f"## {prec}", "", verdict(res, vif, corr, prec), "",
               f"Languages with a missing share (gap lower bound <= 0.02 rule in the source): {n_nan} of {len(tab)}.", "",
               "### Predictor collinearity (Spearman among FP FVU, tokens per sentence, rms norm; VIF on ranks)", "",
               _md(corr.reset_index().rename(columns={"index": "predictor"}), ["predictor"] + list(PREDICTORS)), "", _md(vif, ["predictor", "vif"], 2), "",
               "### Correlations with restoration outcomes (95 %% language-cluster bootstrap CI, B=%d, seed %d)" % (a.boot, a.seed), "",
               _md(res, ["outcome", "predictor", "kind", "n", "point", "lo", "hi"], 2), ""]
        secs.append("\n".join(sec))
        corr.to_csv(out / f"predictor_corr_{prec}.csv"); vif.to_csv(out / f"vif_{prec}.csv", index=False)
    pd.concat(tabs).to_csv(out / "cross_language.csv", index=False)
    pd.concat(ress).to_csv(out / "cross_language_stats.csv", index=False)
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    head = ["# Q1 cross-language FVU analysis (exploratory)", "",
            "Verdict first; every number below was computed by `scripts/g0/srw/q1_fvu.py` from the files listed under Provenance.", ""]
    tail = ["## What these CIs do not cover", "",
            "- Language-cluster bootstrap over 27 languages only: it does not cover sentence sampling noise inside the 300 sentences per language (the shares' own CIs in `rescue.csv` are not propagated).",
            "- One GPTQ seed / one quantized weight state per precision, one SAE (Gemma Scope 16k, layer 12), FLORES only, 300 sentences per language; languages are fixed, not drawn from a population.",
            "- Correlation across 27 languages is not causal; languages differ simultaneously in script, fertility, residual norm and FVU, which is exactly what the VIF table measures.",
            "- Tokens per sentence is mean `ntok` of the unedited items (max |mean ntok x 300 - fidelity rows| over languages = %.3g)" % tok_check + "; rms norm and FVU are the FP values from `fidelity.csv`.",
            "- The hypothesis was formed after seeing rho of about 0.93 on these same files, so the CIs are descriptive, not confirmatory. Percentile bootstrap with few clusters is anti-conservative at the tails.",
            "- Within-language (sentence-level) test needs per-sentence FVU from job J1 and is not run here.", "",
            "## Provenance", ""] + [f"- `{p}` sha256 `{sha(p)}`" for p in (a.fidelity, a.rescue, a.items)]
    (out / "report.md").write_text("\n".join(head + secs + tail) + "\n")
    print("wrote", out / "report.md")


if __name__ == "__main__":
    main()
