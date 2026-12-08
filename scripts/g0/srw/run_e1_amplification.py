"""Run SRW experiment E1 stages 1-2 (CPU) on the saved per-sentence NLL item files.

Default: GPTQ INT4 vs FP (27 FLORES languages x 300 sentences, K64 group, 3 control draws), from
../transfer_runs/func_inputs/gptq_eval/func_lm_eval_{FP,INT4}.pt (the rescue and gain jobs re-ran the same configs bit-identically).
Writes CSVs + summary.json to out/srw/e1_amplification/<tag>/ . Needs torch (for torch.load) + numpy/scipy/pandas.

  python scripts/g0/srw/run_e1_amplification.py                                   # gptq_int4 (main)
  python scripts/g0/srw/run_e1_amplification.py --quant gptq_eval/func_lm_eval_INT6.pt --tag gptq_int6
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srw import e1_amplification as e1

REPO = Path(__file__).resolve().parents[3]
FUNC = REPO.parent / "transfer_runs" / "func_inputs"
K = "K64"


def load(path):
    import torch
    d = torch.load(path, weights_only=False)
    return d


def build(fp, q):
    """{lang: raw} from the FP and quantized item dicts; checks pairing (same ids, same token counts)."""
    data = {}
    for c in fp["languages"]:
        if fp["ids"][c] != q["ids"][c]:
            raise ValueError(f"{c}: sentence ids differ between states")
        raw = {}
        for s, d in (("fp", fp), ("q", q)):
            it = d["items"]
            nt = it[f"{c}|none"]["ntok"].numpy()
            ctrl_names = sorted(k for k in it if k.startswith(f"{c}|ctrl") and k.endswith(f"_{K}@{c}"))
            raw[s] = {"none": it[f"{c}|none"]["nll"].numpy(), "group": it[f"{c}|zero_{K}@{c}"]["nll"].numpy(),
                      "ctrls": np.stack([it[k]["nll"].numpy() for k in ctrl_names])}
            if "ntok" in raw and not np.array_equal(raw["ntok"], nt):
                raise ValueError(f"{c}: token counts differ between states")
            raw["ntok"] = nt
            raw[f"n_ctrl_{s}"] = len(ctrl_names)
        data[c] = raw
    return data


def check_against_archive(tab, archive_csv, qlabel):
    """Max |difference| between recomputed E and the archived phase1_func_analysis effects (same definition)."""
    if not Path(archive_csv).exists():
        return None
    a = pd.read_csv(archive_csv)
    t = tab.set_index("language")
    diffs = []
    for lab, col in (("FP", "E_fp"), (qlabel, "E_q")):
        sub = a[a.precision == lab].set_index("language")
        diffs.append(float(np.max(np.abs(sub.loc[t.index, "effect"].values - t[col].values))))
    return max(diffs)


def ratio_robustness(tab, n_boot, seed, thr=0.1):
    """Is the median ratio carried by languages with a small (noisy-denominator-prone) FP effect? Language-cluster bootstrap CIs.
    pooled_ratio = sum E_q / sum E_fp over languages (dominated by large-effect languages); medians within E_fp halves and for E_fp > thr."""
    efp, eq, nr = tab.E_fp.values, tab.E_q.values, tab.nratio.values
    med = np.median(efp)
    stats_ = {
        "pooled_ratio": lambda i: eq[i].sum() / efp[i].sum(),
        f"median_ratio_Efp_gt_{thr}": lambda i: np.median((eq / efp)[i][efp[i] > thr]) if np.any(efp[i] > thr) else np.nan,
        f"median_nratio_Efp_gt_{thr}": lambda i: np.median(nr[i][efp[i] > thr]) if np.any(efp[i] > thr) else np.nan,
        "median_ratio_low_Efp_half": lambda i: np.median((eq / efp)[i][efp[i] < med]) if np.any(efp[i] < med) else np.nan,
        "median_ratio_high_Efp_half": lambda i: np.median((eq / efp)[i][efp[i] >= med]) if np.any(efp[i] >= med) else np.nan,
        "median_dE_low_Efp_half": lambda i: np.median((eq - efp)[i][efp[i] < med]) if np.any(efp[i] < med) else np.nan,
        "median_dE_high_Efp_half": lambda i: np.median((eq - efp)[i][efp[i] >= med]) if np.any(efp[i] >= med) else np.nan,
    }
    L = len(efp); allidx = np.arange(L)
    li = np.random.default_rng(seed).integers(0, L, size=(n_boot, L))
    n_in = {"pooled_ratio": L, f"median_ratio_Efp_gt_{thr}": int((efp > thr).sum()), f"median_nratio_Efp_gt_{thr}": int((efp > thr).sum()),
            "median_ratio_low_Efp_half": int((efp < med).sum()), "median_ratio_high_Efp_half": int((efp >= med).sum()),
            "median_dE_low_Efp_half": int((efp < med).sum()), "median_dE_high_Efp_half": int((efp >= med).sum())}
    rows = []
    for name, f in stats_.items():
        lo, hi = e1.pct_ci(np.array([f(r) for r in li]))
        rows.append({"statistic": name, "point": float(f(allidx)), "lang_lo": lo, "lang_hi": hi, "n_lang": n_in[name]})
    loo_r = [np.median(np.delete(eq / efp, i)) for i in range(L)]; loo_d = [np.median(np.delete(eq - efp, i)) for i in range(L)]
    rows.append({"statistic": "median_ratio_leave_one_language_out", "point": float(np.median(eq / efp)), "lang_lo": min(loo_r), "lang_hi": max(loo_r), "n_lang": L - 1})
    rows.append({"statistic": "median_dE_leave_one_language_out", "point": float(np.median(eq - efp)), "lang_lo": min(loo_d), "lang_hi": max(loo_d), "n_lang": L - 1})
    return pd.DataFrame(rows)


def run(fp_path, q_path, out_dir, n_boot, n_null, n_split, seed, archive_csv=None, qlabel="INT4"):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    fp, q = load(fp_path), load(q_path)
    data = build(fp, q)
    langs = list(data)
    summ = {"fp": str(fp_path), "q": str(q_path), "precision_q": q["precision"], "n_languages": len(langs), "n_sentences": len(fp["ids"][langs[0]]),
            "n_controls": int(data[langs[0]]["n_ctrl_q"]), "n_boot": n_boot, "seed": seed}

    # ---- stage 1: language level
    tab, samples = e1.language_table({c: {k: v for k, v in r.items() if k in ("ntok", "fp", "q")} for c, r in data.items()}, n_boot=n_boot, seed=seed)
    tab["code"] = tab["language"].str.split("_").str[0]

    # ---- control-draw sampling (the sentence bootstrap holds the k drawn control sets fixed): per-draw values + combined SE / CI / Holm
    from scipy import stats as _st
    P = {c: e1.prepare(data[c]) for c in langs}
    k = int(data[langs[0]]["n_ctrl_q"])
    t = tab.set_index("language")
    cd_rows, draw_E = [], {}
    for c in langs:
        efp_d, eq_d = e1.control_draw_E(P[c]); draw_E[c] = (efp_d, eq_d)
        Lfp, Lq = t.loc[c, "L_fp"], t.loc[c, "L_q"]
        r = {"language": c}
        for name, vals, pt in (("dE", eq_d - efp_d, t.loc[c, "dE"]), ("ratio", eq_d / efp_d, t.loc[c, "ratio"]),
                               ("dnE", eq_d / Lq - efp_d / Lfp, t.loc[c, "dnE"])):
            se, sb, sc = e1.total_se(samples[c][name], vals)
            for j, v in enumerate(vals):
                r[f"{name}_draw{j}"] = float(v)
            r[f"{name}_se_sent"], r[f"{name}_se_ctrl"], r[f"{name}_se_tot"] = sb, sc, se
            r[f"{name}_tot_lo"], r[f"{name}_tot_hi"] = pt - 1.96 * se, pt + 1.96 * se
            null = 1.0 if name == "ratio" else 0.0
            r[f"p_{name}_tot"] = float(2 * _st.norm.sf(abs(pt - null) / se))
        cd_rows.append(r)
    cd = pd.DataFrame(cd_rows)
    tab = tab.merge(cd, on="language")
    for name in ("dE", "dnE"):
        tab[f"holm_{name}_tot"] = e1.holm(tab[f"p_{name}_tot"].values)
        tab[f"holm_{name}_tot_pos"] = tab[f"holm_{name}_tot"] & (tab[name] > 0)
    summ["control_draws"] = {}
    for j in range(k):
        ef = np.array([draw_E[c][0][j] for c in langs]); eqq = np.array([draw_E[c][1][j] for c in langs])
        summ["control_draws"][f"draw{j}"] = {"median_ratio": float(np.median(eqq / ef)), "median_dE": float(np.median(eqq - ef)),
                                             "n_dE_positive": int(np.sum(eqq > ef)), "n_fp_nonpositive": int(np.sum(ef <= 0))}
    if archive_csv:
        summ["max_abs_diff_vs_archive"] = check_against_archive(tab, archive_csv, qlabel)
    tab.to_csv(out / "language_level.csv", index=False)
    agg = e1.aggregate(tab, samples, seed=seed)
    agg.to_csv(out / "aggregates.csv", index=False)
    rr = ratio_robustness(tab, n_boot, seed + 13)
    rr.to_csv(out / "ratio_robustness.csv", index=False)
    summ["ratio_robustness"] = rr.set_index("statistic")[["point", "lang_lo", "lang_hi", "n_lang"]].to_dict(orient="index")
    summ["counts"] = {"dE_positive": int((tab.dE > 0).sum()), "dE_ci_excl0_positive": int(tab.ci_dE_excl0_pos.sum()),
                      "dE_ci_excl0_negative": int((tab.dE_hi < 0).sum()), "dE_holm_positive": int(tab.holm_dE_pos.sum()),
                      "dE_holm_negative": int((tab.holm_dE & (tab.dE < 0)).sum()),
                      "dnE_positive": int((tab.dnE > 0).sum()), "dnE_ci_excl0_positive": int((tab.dnE_lo > 0).sum()), "dnE_holm_positive": int(tab.holm_dnE_pos.sum()),
                      "nratio_gt1": int((tab.nratio > 1).sum()), "ratio_gt1": int((tab.ratio > 1).sum()),
                      "ratio_lo_gt_1": int((tab.ratio_lo > 1).sum()), "ratio_lo_gt_1p33": int((tab.ratio_lo > 1.33).sum()),
                      "nratio_lo_gt_1": int((tab.nratio_lo > 1).sum()), "fp_ci_lo_le0": int((tab.E_fp_lo <= 0).sum()),
                      # with control-draw sampling added to the sentence-bootstrap SE (normal approximation)
                      "dE_tot_ci_excl0_positive": int((tab.dE_tot_lo > 0).sum()), "dE_tot_ci_excl0_negative": int((tab.dE_tot_hi < 0).sum()),
                      "dE_tot_holm_positive": int(tab.holm_dE_tot_pos.sum()), "dE_tot_holm_negative": int((tab.holm_dE_tot & (tab.dE < 0)).sum()),
                      "dnE_tot_ci_excl0_positive": int((tab.dnE_tot_lo > 0).sum()), "dnE_tot_holm_positive": int(tab.holm_dnE_tot_pos.sum()),
                      "ratio_tot_lo_gt_1": int((tab.ratio_tot_lo > 1).sum()),
                      "n_dE_positive_all_draws": int((tab[[f"dE_draw{j}" for j in range(k)]] > 0).all(axis=1).sum()),
                      "median_dE_se_ctrl_over_se_sent": float((tab.dE_se_ctrl / tab.dE_se_sent).median())}

    # ---- stage 1b: additive vs multiplicative
    efp, eq = tab.E_fp.values, tab.E_q.values
    shp = e1.shape_tests(efp, eq)
    S_fp = np.stack([samples[c]["E_fp"] for c in langs], 1); S_q = np.stack([samples[c]["E_q"] for c in langs], 1)
    rng = np.random.default_rng(seed + 7)
    B = S_fp.shape[0]; nb = min(B, 2000)
    rows_b = rng.choice(B, nb, replace=False); li = rng.integers(0, len(langs), size=(nb, len(langs)))
    boot = {k: [] for k in shp}
    for j in range(nb):
        x = S_fp[rows_b[j], li[j]]; y = S_q[rows_b[j], li[j]]
        if np.ptp(x) == 0:
            continue
        s = e1.shape_tests(x, y)
        for k in shp:
            boot[k].append(s[k])
    shape_rows = [{"statistic": k, "point": v, "two_stage_lo": e1.pct_ci(boot[k])[0], "two_stage_hi": e1.pct_ci(boot[k])[1]} for k, v in shp.items()]
    pd.DataFrame(shape_rows).to_csv(out / "shape_tests.csv", index=False)

    # noise nulls for the ratio-vs-E_fp and dE-vs-E_fp correlations
    nfp = S_fp - S_fp.mean(0, keepdims=True); nq = S_q - S_q.mean(0, keepdims=True)
    sel = np.random.default_rng(seed + 11).choice(B, min(n_null, B), replace=False)
    null_rows = []
    for model, param in (("mult", shp["r_mult"]), ("add", shp["c_add"])):
        nl = e1.corr_null(efp, nfp[sel], nq[sel], model, param)
        for stat in ("rho_ratio_efp", "rho_dE_efp"):
            v = nl[stat]; v = v[np.isfinite(v)]; obs = shp[stat]
            null_rows.append({"model": model, "param": param, "statistic": stat, "observed": obs, "null_median": float(np.median(v)),
                              "null_lo": float(np.percentile(v, 2.5)), "null_hi": float(np.percentile(v, 97.5)),
                              "p_le_obs": float((1 + np.sum(v <= obs)) / (v.size + 1)), "p_ge_obs": float((1 + np.sum(v >= obs)) / (v.size + 1))})
    # heterogeneity-aware permutation nulls (language-specific increase / ratio, unrelated to E_fp)
    pn = e1.perm_shape_null(efp, eq, n_null, seed + 100)
    for model, key, stat in (("add_het_perm", "add_het_rho_ratio_efp", "rho_ratio_efp"), ("mult_het_perm", "mult_het_rho_dE_efp", "rho_dE_efp")):
        v = pn[key]; obs = shp[stat]
        null_rows.append({"model": model, "param": float("nan"), "statistic": stat, "observed": obs, "null_median": float(np.median(v)),
                          "null_lo": float(np.percentile(v, 2.5)), "null_hi": float(np.percentile(v, 97.5)),
                          "p_le_obs": float((1 + np.sum(v <= obs)) / (v.size + 1)), "p_ge_obs": float((1 + np.sum(v >= obs)) / (v.size + 1))})
    pd.DataFrame(null_rows).to_csv(out / "corr_nulls.csv", index=False)

    # split halves: x (E_fp) from one half, ratio / dE / E_q from the other -> no shared sentence noise
    A, Bh =e1.split_halves(summ["n_sentences"], n_split, seed + 3)
    sp = {"rho_ratioB_efpA": [], "rho_dEB_efpA": [], "loglog_slope_EqB_EfpA": [], "ols_slope_EqB_EfpA_ex_max": [], "rho_ratioB_efpB": []}
    for a, b in zip(A, Bh):
        for x_idx, y_idx in ((a, b), (b, a)):
            ex = np.array([e1.pooled(P[c]["d_fp"][x_idx], P[c]["ntok"][x_idx]) for c in langs])
            yf = np.array([e1.pooled(P[c]["d_fp"][y_idx], P[c]["ntok"][y_idx]) for c in langs])
            yq = np.array([e1.pooled(P[c]["d_q"][y_idx], P[c]["ntok"][y_idx]) for c in langs])
            sp["rho_ratioB_efpA"].append(e1.spearman_rows(yq / yf, ex)[0])
            sp["rho_ratioB_efpB"].append(e1.spearman_rows(yq / yf, yf)[0])
            sp["rho_dEB_efpA"].append(e1.spearman_rows(yq - yf, ex)[0])
            pos = (ex > 0) & (yq > 0)
            sp["loglog_slope_EqB_EfpA"].append(e1._ols(np.log(ex[pos]), np.log(yq[pos]))[1])
            keep = ex < ex.max()
            sp["ols_slope_EqB_EfpA_ex_max"].append(e1._ols(ex[keep], yq[keep])[1])
    pd.DataFrame([{"statistic": k, "median": float(np.median(v)), "p2.5": float(np.percentile(v, 2.5)), "p97.5": float(np.percentile(v, 97.5)), "n": len(v)}
                  for k, v in sp.items()]).to_csv(out / "split_half.csv", index=False)

    # ---- stage 2: sentence level
    srows, qrows, sent = [], [], []
    for c in langs:
        p = P[c]
        s = e1.sentence_summary_one(p); s["language"] = c; s["control_split_agreement"] = e1.control_split_agreement(p)
        srows.append(s)
        for by in ("dbase", "base_fp", "base_q"):
            for r in e1.quartiles_one(p, by=by):
                qrows.append({"language": c, "by": by, **r})
        nt = p["ntok"].astype(float)
        sent.append(pd.DataFrame({"language": c, "position": np.arange(nt.size), "ntok": p["ntok"], "e_fp": p["d_fp"] / nt, "e_q": p["d_q"] / nt,
                                  "de": (p["d_q"] - p["d_fp"]) / nt, "base_fp": p["base_fp"] / nt, "base_q": p["base_q"] / nt,
                                  "dbase": (p["base_q"] - p["base_fp"]) / nt}))
    sdf = pd.DataFrame(srows); sdf.to_csv(out / "sentence_level_by_language.csv", index=False)
    qdf = pd.DataFrame(qrows); qdf.to_csv(out / "quartiles.csv", index=False)
    sall = pd.concat(sent, ignore_index=True); sall.to_csv(out / "sentences.csv", index=False)

    # within-language FE slope and permutation null for the median within-language rho(de, dbase)
    dm = sall.groupby("language")[["de", "dbase", "base_fp"]].transform(lambda v: v - v.mean())
    fe_slope = float(np.sum(dm.de * dm.dbase) / np.sum(dm.dbase ** 2))
    xs = [g.de.values for _, g in sall.groupby("language", sort=False)]
    null_db = e1.perm_null_median_rho(xs, [g.dbase.values for _, g in sall.groupby("language", sort=False)], 500, seed + 5)
    null_bf = e1.perm_null_median_rho(xs, [g.base_fp.values for _, g in sall.groupby("language", sort=False)], 500, seed + 6)
    med_db = float(sdf.rho_de_dbase.median()); med_bf = float(sdf.rho_de_basefp.median())
    lowq = qdf[(qdf.by == "dbase") & (qdf.quartile == 1)]
    highq = qdf[(qdf.by == "dbase") & (qdf.quartile == 4)]
    summ["sentence"] = {
        "share_pos_all": float((sall.de > 0).mean()), "share_pos_median_lang": float(sdf.share_pos.median()),
        "n_lang_share_pos_gt_half": int((sdf.share_pos > 0.5).sum()),
        "median_de_median_lang": float(sdf.median_de.median()), "n_lang_median_de_pos": int((sdf.median_de > 0).sum()),
        "top10_basefp_share_median": float(sdf.top10_basefp_share.median()), "top10_baseq_share_median": float(sdf.top10_baseq_share.median()),
        "top10_dbase_share_median": float(sdf.top10_dbase_share.median()), "tok_share_top10_basefp_median": float(sdf.tok_share_top10_basefp.median()),
        "n_for_half_median": float(sdf.n_for_half.median()), "n_lang_dE_trim5_pos": int((sdf.dE_trim5 > 0).sum()),
        "dE_trim5_median": float(sdf.dE_trim5.median()),
        "rho_de_dbase_median": med_db, "rho_de_dbase_perm_p_ge": float((1 + np.sum(null_db >= med_db)) / (null_db.size + 1)),
        "rho_de_dbase_perm_null_95": [float(np.percentile(null_db, 2.5)), float(np.percentile(null_db, 97.5))],
        "rho_de_basefp_median": med_bf, "rho_de_basefp_perm_p_ge": float((1 + np.sum(null_bf >= med_bf)) / (null_bf.size + 1)),
        "fe_slope_de_on_dbase": fe_slope,
        "lowest_dbase_quartile_median_ratio": float(lowq.ratio.median()), "lowest_dbase_quartile_n_ratio_gt1": int((lowq.ratio > 1).sum()),
        "lowest_dbase_quartile_median_dE": float(lowq.dE.median()), "lowest_dbase_quartile_n_dE_pos": int((lowq.dE > 0).sum()),
        "highest_dbase_quartile_median_ratio": float(highq.ratio.median()), "highest_dbase_quartile_median_dE": float(highq.dE.median()),
        "control_split_agreement_median": float(sdf.control_split_agreement.median()),
    }
    qsum = qdf.groupby(["by", "quartile"]).agg(median_dE=("dE", "median"), median_ratio=("ratio", "median"), n_dE_pos=("dE", lambda v: int((v > 0).sum())),
                                                n_ratio_gt1=("ratio", lambda v: int((v > 1).sum())), median_key=("mean_key", "median")).reset_index()
    qsum.to_csv(out / "quartiles_summary.csv", index=False)
    summ["shape"] = shp
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    return summ


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fp", default=str(FUNC / "gptq_eval" / "func_lm_eval_FP.pt"))
    ap.add_argument("--quant", default="gptq_eval/func_lm_eval_INT4.pt", help="path relative to transfer_runs/func_inputs or absolute")
    ap.add_argument("--archive", default="analysis_gptq_eval/effects_by_language.csv")
    ap.add_argument("--tag", default="gptq_int4")
    ap.add_argument("--out", default=str(REPO / "out" / "srw" / "e1_amplification"))
    ap.add_argument("--n-boot", type=int, default=10000); ap.add_argument("--n-null", type=int, default=2000)
    ap.add_argument("--n-split", type=int, default=250); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    qp = Path(a.quant); qp = qp if qp.is_absolute() else FUNC / qp
    arch = Path(a.archive); arch = arch if arch.is_absolute() else FUNC / arch
    s = run(a.fp, qp, Path(a.out) / a.tag, a.n_boot, a.n_null, a.n_split, a.seed, arch, qlabel=None or Path(qp).stem.split("_")[-1])
    print(json.dumps({k: s[k] for k in ("precision_q", "max_abs_diff_vs_archive", "counts") if k in s}, indent=1))


if __name__ == "__main__":
    main()
