"""SRW Q2 follow-up (CPU, descriptive): why do the activity-matched control spans of English (and one of Japanese) overlap the dominant damage direction as strongly as the K64 span?

Inputs: the stored Q2 fits (`q2_fits.pt`: per-language mean damage `mu`, oracle eigenvectors V (top 64 of the damage second moment), span index lists and orthonormal span bases), the groups manifest and the dev
selectivity file the manifest was built from (rates and mean activations per language and feature) and the Gemma Scope layer-12 16k canonical SAE decoder (`params.npz`, average_l0_82; NOT stored in the job,
fetched from the public release; its identity is checked by recomputing every stored span basis from it).
Everything here is a pure function of arrays; `main` only loads files and writes CSVs. No verdict prose is generated (the report is written by the analyst).

Overlap ov(A, B) = |U_A^T U_B|_F^2 / min(k_A, k_B) as in q2_fit.subspace_overlap."""
import numpy as np

from srw import q2_fit as qf

LATIN_SCRIPT = ("Latn",)


def script_of(code):
    return code.split("_", 1)[1]


def is_latin(code):
    return script_of(code) in LATIN_SCRIPT


def unit_rows(W, eps=1e-12):
    W = np.asarray(W, dtype=np.float64)
    n = np.linalg.norm(W, axis=1, keepdims=True)
    return W / np.maximum(n, eps)


def feature_cos2(W_unit, V):
    """Squared norm of the projection of every unit decoder row onto span(V) (columns of V, orthonormalised): the fraction of the row's direction inside the damage subspace. Shape [n_features]."""
    Q = qf.orthonormal_basis(np.asarray(V, dtype=np.float64).T)
    return np.sum((W_unit @ Q) ** 2, axis=1)


def span_overlap_rows(rows, V):
    """Overlap of span(rows) with span(V) (rows [n, d], V [d, k])."""
    return qf.subspace_overlap(np.asarray(rows, dtype=np.float64).T, np.asarray(V, dtype=np.float64))


def leave_one_out_overlaps(W, idx, V):
    """For span(W[idx]) and a subspace V: the overlap with every single feature removed, and the full-span overlap. Returns (full, array over idx order)."""
    full = span_overlap_rows(W[idx], V)
    loo = np.array([span_overlap_rows(W[np.delete(np.asarray(idx), j)], V) for j in range(len(idx))])
    return full, loo


def greedy_leverage_removal(W, idx, V, max_remove=5, rtol_stop=0.0):
    """Remove, one at a time, the feature whose removal lowers the overlap most; returns [(removed feature, overlap after removal)], starting with ('none', full overlap)."""
    idx = list(idx)
    out = [(None, span_overlap_rows(W[idx], V))]
    for _ in range(min(max_remove, len(idx) - 1)):
        full, loo = leave_one_out_overlaps(W, idx, V)
        j = int(np.argmin(loo))
        out.append((int(idx[j]), float(loo[j])))
        idx.pop(j)
    return out


def cross_overlap_matrix(bases, order=None):
    """{name: basis [d, k]} -> (names, matrix of overlaps ov(A_i, A_j)); the diagonal is 1."""
    names = list(order or bases)
    n = len(names)
    M = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            M[i, j] = M[j, i] = qf.subspace_overlap(bases[names[i]], bases[names[j]])
    return names, M


def pair_group_stats(M, names, flags):
    """Mean off-diagonal overlap of the pairs (a) both flagged, (b) one flagged, (c) none flagged. flags: bool array over names."""
    f = np.asarray(flags, dtype=bool)
    n = len(names)
    iu = np.triu_indices(n, 1)
    both = f[iu[0]] & f[iu[1]]
    none = ~f[iu[0]] & ~f[iu[1]]
    mixed = ~(both | none)
    vals = M[iu]
    return {"within_flagged": float(vals[both].mean()) if both.any() else np.nan, "mixed": float(vals[mixed].mean()) if mixed.any() else np.nan,
            "within_unflagged": float(vals[none].mean()) if none.any() else np.nan}


def cluster_bootstrap_pair_stats(M, names, flags, B=2000, seed=0):
    """Language-cluster bootstrap of `pair_group_stats`: languages are resampled with replacement, pairs of two copies of the same language are dropped. Returns {key: (lo, hi)} (percentile 95 %) and the point estimate."""
    rng = np.random.default_rng(seed)
    n = len(names)
    f = np.asarray(flags, dtype=bool)
    keys = ("within_flagged", "mixed", "within_unflagged")
    draws = {k: [] for k in keys}
    for _ in range(B):
        s = rng.integers(0, n, n)
        a, b = np.meshgrid(s, s, indexing="ij")
        keep = a < b                       # distinct resampled positions ...
        keep &= a != b
        va, vb = a[keep], b[keep]
        distinct = va != vb
        va, vb = va[distinct], vb[distinct]
        vals = M[va, vb]
        fa_, fb_ = f[va], f[vb]
        both, none = fa_ & fb_, ~fa_ & ~fb_
        mixed = ~(both | none)
        for k, m in zip(keys, (both, mixed, none)):
            draws[k].append(vals[m].mean() if m.any() else np.nan)
    point = pair_group_stats(M, names, f)
    ci = {k: (float(np.nanpercentile(draws[k], 2.5)), float(np.nanpercentile(draws[k], 97.5))) for k in keys}
    return point, ci


def density_row(rates, own, idx):
    """Cross-language activity of a feature set `idx` for language index `own`. rates [n_lang, n_feat]. Returns the mean own rate, the mean rate over the other languages, own/other ratio of means,
    the share of firing mass outside the own language (1 - own/sum over languages; uniform = (n-1)/n) and the mean number of other languages in which a feature fires at at least half of its own rate."""
    r = np.asarray(rates, dtype=np.float64)[:, list(idx)]
    n = r.shape[0]
    own_r = r[own]
    oth = (r.sum(0) - own_r) / (n - 1)
    mass_other = 1.0 - own_r / np.maximum(r.sum(0), 1e-30)
    broad = ((r >= 0.5 * own_r[None, :]).sum(0) - 1)
    return {"own_rate": float(own_r.mean()), "other_rate": float(oth.mean()), "ratio_own_over_other": float(own_r.mean() / max(oth.mean(), 1e-30)),
            "share_mass_other_langs": float(mass_other.mean()), "n_other_langs_at_half_own_rate": float(broad.mean())}


def feature_bootstrap_ci(rates, own, idx, key, B=2000, seed=0):
    """95 % percentile CI of density_row[key] resampling the FEATURES of one language (valid for statements about that language's feature set, not about languages in general)."""
    rng = np.random.default_rng(seed)
    idx = np.asarray(list(idx))
    vals = []
    for _ in range(B):
        vals.append(density_row(rates, own, idx[rng.integers(0, len(idx), len(idx))])[key])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def cluster_mean_ci(x, B=2000, seed=0, level=0.95):
    """Mean of per-language values and its language-cluster percentile bootstrap interval (languages resampled with replacement)."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)])
    a = (1 - level) / 2
    return float(x.mean()), float(np.quantile(m, a)), float(np.quantile(m, 1 - a))


def flagged_in_sets(sets, flagged_ids):
    """For a list of feature-id lists: the sorted flagged ids that each contains."""
    fl = set(flagged_ids)
    return [sorted(set(s) & fl) for s in sets]


def language_contrast_direction(W, mean_act, own):
    """Residual-space direction of the language's SAE activity contrast: sum_f (mean_act[own, f] - mean_act[others, f]) W[f]. mean_act [n_lang, n_feat], W [n_feat, d]."""
    a = np.asarray(mean_act, dtype=np.float64)
    c = a[own] - np.delete(a, own, axis=0).mean(0)
    return c @ np.asarray(W, dtype=np.float64)


def cos(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))


def restricted_selectivity(sel, exclude):
    """A copy of the dev view (torch tensors) whose control pool (supported and not selective) additionally excludes the features flagged in the bool mask `exclude`."""
    import torch
    out = dict(sel)
    out["supported"] = sel["supported"] & ~torch.as_tensor(np.asarray(exclude, dtype=bool))
    return out


# ------------------------------------------------------------------------------------------------ driver
COS2_FLAG = 0.2          # prespecified: a decoder row is "damage-aligned" if its squared cosine to V1_l exceeds this


def _write(df, path):
    df.to_csv(path, index=False, float_format="%.6g")


def run(job_dir, sae_path, selectivity_path, manifest_path, out_dir, n_boot=2000, log=print, q1_controls=None):
    import json
    from pathlib import Path

    import pandas as pd
    import torch

    import phase1_func_groups as pg

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fits = torch.load(Path(job_dir) / "q2_fits.pt", weights_only=False)
    langs = list(fits["languages"])
    sel = pg.dev_view(torch.load(selectivity_path, weights_only=False))
    man = json.load(open(manifest_path))
    assert list(man["languages"]) == langs
    p = np.load(sae_path)
    W = np.asarray(p["W_dec"], dtype=np.float64)
    d = W.shape[1]
    Wu = unit_rows(W)
    rates = sel["rates"].numpy().astype(np.float64)
    mact = sel["mean_activation"].numpy().astype(np.float64)
    ctrl_names = sorted(fits["span_idx"])
    ctrl_names = [n for n in ctrl_names if n != "k64span"]
    Vg = fits["oracle"]["global"].astype(np.float64)
    mug = np.asarray(fits["global"]["models"]["mean"]["mu"], dtype=np.float64)

    # --- identity check of the downloaded decoder: stored span bases == spans recomputed from it
    rows = []
    for name in ["k64span"] + ctrl_names:
        for l in langs:
            Q = np.asarray(fits["span_basis_float32"][name][l], dtype=np.float64)
            ix = fits["span_idx"][name][l]
            rows.append({"span": name, "language": l, "n_features": len(ix), "overlap_with_stored_basis": span_overlap_rows(W[ix], Q)})
    ident = pd.DataFrame(rows)
    _write(ident, out / "sae_identity_check.csv")
    log(f"SAE identity: min overlap with stored basis {ident.overlap_with_stored_basis.min():.6f}")

    V1 = {l: np.asarray(fits["oracle"]["lang"][l], dtype=np.float64) for l in langs}
    dom = int(np.argmax(np.abs(Vg[:, 0])))
    e_dom = np.zeros(d); e_dom[dom] = 1.0

    # --- (a) overlaps of K64 and the controls with the damage subspaces, per language
    ra = []
    for l in langs:
        r = {"language": l, "script": script_of(l)}
        for k in (1, 2, 8, 64):
            for name in ["k64span"] + ctrl_names:
                r[f"ov_V{k}_{name}"] = span_overlap_rows(W[fits["span_idx"][name][l]], V1[l][:, :k])
        for name in ["k64span"] + ctrl_names:
            ix = fits["span_idx"][name][l]
            c2 = feature_cos2(Wu[ix], V1[l][:, :1])
            r[f"ov_globalV1_{name}"] = span_overlap_rows(W[ix], Vg[:, :1])
            r[f"ov_dominant_coord_{name}"] = span_overlap_rows(W[ix], e_dom[:, None])
            r[f"n_flagged_{name}"] = int((c2 > COS2_FLAG).sum())
            r[f"max_cos2_V1_{name}"] = float(c2.max())
        rows_ctl = [r[f"ov_V1_{n}"] for n in ctrl_names]
        r["ov_V1_ctrl_mean"] = float(np.mean(rows_ctl))
        ra.append(r)
    A = pd.DataFrame(ra)
    _write(A, out / "a_overlaps_by_language.csv")

    # consistency with the stored principal_angles.csv (the same quantities from the stored bases)
    pa = pd.read_csv(Path(out).parent / "q2_lowrank" / "principal_angles.csv")
    chk = []
    for l in langs:
        for k in (1, 8, 64):
            ref = pa[(pa.language == l) & (pa.subspace == "oracle_V") & (pa.k == k)].iloc[0]
            chk.append(abs(ref.overlap_k64span - A.loc[A.language == l, f"ov_V{k}_k64span"].iloc[0]))
            for n in ctrl_names:
                chk.append(abs(ref[f"overlap_{n}"] - A.loc[A.language == l, f"ov_V{k}_{n}"].iloc[0]))
    log(f"max |recomputed - stored principal_angles overlap| = {max(chk):.2e}")

    # --- (b) direction cosines
    rb = []
    for l in langs:
        i = langs.index(l)
        mu = np.asarray(fits["lang"][l]["models"]["mean"]["mu"], dtype=np.float64)
        contrast = language_contrast_direction(W, mact, i)
        g64 = fits["span_idx"]["k64span"][l]
        k64dir = mact[i, g64] @ W[g64]
        rb.append({"language": l, "script": script_of(l), "abs_cos_V1_lang_V1_global": abs(cos(V1[l][:, 0], Vg[:, 0])), "abs_cos_V1_lang_dominant_coord": abs(V1[l][dom, 0]) / np.linalg.norm(V1[l][:, 0]),
                   "cos_mu_lang_mu_global": cos(mu, mug), "abs_cos_mu_lang_V1_lang": abs(cos(mu, V1[l][:, 0])), "mu_share_dominant_coord": mu[dom] ** 2 / float(mu @ mu),
                   "cos_contrast_mu_global": cos(contrast, mug), "abs_cos_contrast_V1_global": abs(cos(contrast, Vg[:, 0])), "abs_cos_contrast_dominant_coord": abs(contrast[dom]) / np.linalg.norm(contrast),
                   "abs_cos_k64dir_V1_global": abs(cos(k64dir, Vg[:, 0])), "abs_cos_k64dir_dominant_coord": abs(k64dir[dom]) / np.linalg.norm(k64dir),
                   "mean_cos2_k64_features_V1_lang": float(feature_cos2(Wu[g64], V1[l][:, :1]).mean()),
                   "mean_cos2_ctrl_features_V1_lang": float(np.mean([feature_cos2(Wu[fits["span_idx"][n][l]], V1[l][:, :1]).mean() for n in ctrl_names]))})
    B = pd.DataFrame(rb)
    _write(B, out / "b_direction_cosines.csv")

    # --- the features responsible: all 16384 decoder rows against V1_global / the dominant coordinate
    c2_dom = Wu[:, dom] ** 2
    top = np.argsort(-c2_dom)[:20]
    peak = sel["peak"].numpy()
    selective = sel["selective"].numpy()
    supported = sel["supported"].numpy()
    rt = []
    for f in top:
        r = {"feature": int(f), "cos2_dominant_coord": float(c2_dom[f]), "cos2_V1_global": float(feature_cos2(Wu[f:f + 1], Vg[:, :1])[0]), "decoder_norm": float(np.linalg.norm(W[f])), "selective": bool(selective[f]),
             "supported": bool(supported[f]), "peak_language": langs[int(peak[f])] if selective[f] else "", "rate_eng": float(rates[0, f]), "rate_max_other": float(rates[1:, f].max()), "rate_mean_all": float(rates[:, f].mean()),
             "in_eng_K64": f in set(fits["span_idx"]["k64span"]["eng_Latn"])}
        for l in langs:
            for n in ["k64span"] + ctrl_names:
                if f in set(fits["span_idx"][n][l]):
                    r.setdefault("member_of", []).append(f"{l}:{n}")
        r["member_of"] = ";".join(r.get("member_of", []))
        rt.append(r)
    _write(pd.DataFrame(rt), out / "top_dominant_coord_features.csv")
    allc2 = feature_cos2(Wu, Vg[:, :1])
    log(f"features with cos2(V1_global)>{COS2_FLAG}: {(allc2 > COS2_FLAG).sum()}; with cos2(dominant coord)>{COS2_FLAG}: {(c2_dom > COS2_FLAG).sum()}")

    # --- (c) span-to-span overlap, Latin vs other scripts
    bases = {l: np.asarray(fits["span_basis_float32"]["k64span"][l], dtype=np.float64) for l in langs}
    names, M = cross_overlap_matrix(bases, langs)
    _write(pd.DataFrame(M, index=names, columns=names).reset_index(names="language"), out / "c_k64_span_overlap_matrix.csv")
    P = np.eye(d) - np.outer(e_dom, e_dom)           # deflate the dominant coordinate and re-orthonormalise
    bases_d = {l: qf.orthonormal_basis((P @ bases[l]).T) for l in langs}
    _, Md = cross_overlap_matrix(bases_d, langs)
    _write(pd.DataFrame(Md, index=names, columns=names).reset_index(names="language"), out / "c_k64_span_overlap_matrix_deflated.csv")
    flags = np.array([is_latin(l) for l in langs])
    rc = []
    for label, MM in (("raw", M), ("deflated_dominant_coord", Md)):
        pt, ci = cluster_bootstrap_pair_stats(MM, names, flags, B=n_boot, seed=0)
        for k in pt:
            rc.append({"matrix": label, "pairs": k, "mean_overlap": pt[k], "ci_lo": ci[k][0], "ci_hi": ci[k][1]})
    for label, MM in (("raw", M), ("deflated_dominant_coord", Md)):
        for l in langs:
            i = langs.index(l)
            oth = np.delete(MM[i], i)
            rc.append({"matrix": label, "pairs": f"mean_overlap_of_{l}_with_others", "mean_overlap": float(oth.mean()), "ci_lo": np.nan, "ci_hi": np.nan})
    _write(pd.DataFrame(rc), out / "c_script_pair_overlaps.csv")

    # --- (d) feature density
    rd = []
    for l in langs:
        i = langs.index(l)
        g64 = fits["span_idx"]["k64span"][l]
        r = {"language": l, "n_selective_all": len(man["groups"][l]["all"]), **{f"k64_{k}": v for k, v in density_row(rates, i, g64).items()}}
        cs = [density_row(rates, i, fits["span_idx"][n][l]) for n in ctrl_names]
        r.update({f"ctrl_{k}": float(np.mean([c[k] for c in cs])) for k in cs[0]})
        r["k64_mean_activation"] = float(mact[i, g64].mean())
        r["ctrl_mean_activation"] = float(np.mean([mact[i, fits["span_idx"][n][l]].mean() for n in ctrl_names]))
        rd.append(r)
    Dn = pd.DataFrame(rd)
    for k in ("k64_ratio_own_over_other", "k64_share_mass_other_langs", "k64_n_other_langs_at_half_own_rate"):
        Dn[f"rank_{k}_eng_among_27"] = np.nan
    ie = langs.index("eng_Latn")
    ci_rows = []
    for k in ("ratio_own_over_other", "share_mass_other_langs", "n_other_langs_at_half_own_rate"):
        lo, hi = feature_bootstrap_ci(rates, ie, fits["span_idx"]["k64span"]["eng_Latn"], k, B=n_boot)
        col = f"k64_{k}"
        order = Dn[col].rank(ascending=True, method="min")
        Dn.loc[Dn.language == "eng_Latn", f"rank_{col}_eng_among_27"] = order[Dn.language == "eng_Latn"].iloc[0]
        ci_rows.append({"statistic": k, "eng_point": float(Dn.loc[Dn.language == "eng_Latn", col].iloc[0]), "eng_feature_bootstrap_lo": lo, "eng_feature_bootstrap_hi": hi,
                        "other26_min": float(Dn.loc[Dn.language != "eng_Latn", col].min()), "other26_median": float(Dn.loc[Dn.language != "eng_Latn", col].median()), "other26_max": float(Dn.loc[Dn.language != "eng_Latn", col].max()),
                        "eng_rank_ascending_of_27": float(order[Dn.language == "eng_Latn"].iloc[0])})
    _write(Dn, out / "d_feature_density_by_language.csv")
    _write(pd.DataFrame(ci_rows), out / "d_english_vs_others.csv")

    # --- (e) controls rebuilt without damage-aligned features; K64 trimmed by the same criterion
    re_rows = []
    check_equal = None
    followup = {"flag_rule": f"cos2(decoder row, V1_lang) > {COS2_FLAG}", "flagged_family_global_V1": [int(x) for x in np.nonzero(feature_cos2(Wu, Vg[:, :1]) > COS2_FLAG)[0]], "k64span_trim": {}, "ctrlspan_redrawn": {}}
    for l in langs:
        i = langs.index(l)
        V = V1[l]
        c2 = feature_cos2(Wu, V[:, :1])
        flagged = c2 > COS2_FLAG
        g64 = fits["span_idx"]["k64span"][l]
        # reproduce the manifest draw first (identity of the construction)
        if l == "eng_Latn":
            fresh = pg.draw_controls(sel, i, torch.tensor(g64), 3, man["seed"])["sets"]
            check_equal = all(sorted(a) == sorted(b) for a, b in zip(fresh, [fits["span_idx"][n][l] for n in ctrl_names]))
        new = pg.draw_controls(restricted_selectivity(sel, flagged), i, torch.tensor(g64), 3, man["seed"])["sets"]
        trimmed = [f for f in g64 if not flagged[f]]
        r = {"language": l, "n_flagged_pool": int((flagged & supported & ~selective).sum()), "n_flagged_in_K64": int(flagged[g64].sum()), "n_flagged_total": int(flagged.sum())}
        for k in (1, 8, 64):
            r[f"ov_V{k}_k64"] = span_overlap_rows(W[g64], V[:, :k])
            r[f"ov_V{k}_k64_trimmed"] = span_overlap_rows(W[trimmed], V[:, :k]) if trimmed else np.nan
            r[f"ov_V{k}_ctrl_orig_mean"] = float(np.mean([span_overlap_rows(W[fits["span_idx"][n][l]], V[:, :k]) for n in ctrl_names]))
            r[f"ov_V{k}_ctrl_redrawn_mean"] = float(np.mean([span_overlap_rows(W[s], V[:, :k]) for s in new]))
            r[f"ov_V{k}_ctrl_redrawn_max"] = float(np.max([span_overlap_rows(W[s], V[:, :k]) for s in new]))
        r["n_trimmed_K64"] = len(trimmed)
        followup["k64span_trim"][l] = [int(x) for x in trimmed]
        followup["ctrlspan_redrawn"][l] = [[int(x) for x in s_] for s_ in new]
        re_rows.append(r)
    log(f"redraw reproduces manifest controls for eng: {check_equal}")
    E = pd.DataFrame(re_rows)
    _write(E, out / "e_redrawn_controls.csv")
    (out / "ada_followup_spans.json").write_text(json.dumps(followup))
    sm = []
    for k in (1, 8, 64):
        for label, cols, drop in (("k64_minus_ctrl_original", (f"ov_V{k}_k64", f"ov_V{k}_ctrl_orig_mean"), ()), ("k64trimmed_minus_ctrl_redrawn", (f"ov_V{k}_k64_trimmed", f"ov_V{k}_ctrl_redrawn_mean"), ())):
            for excl_label, excl in (("all_27", ()), ("excluding_eng_jpn", ("eng_Latn", "jpn_Jpan"))):
                sub = E[~E.language.isin(excl)]
                m, lo, hi = cluster_mean_ci((sub[cols[0]] - sub[cols[1]]).values, B=n_boot)
                sm.append({"subspace": f"V{k}", "contrast": label, "languages": excl_label, "n_languages": len(sub), "mean_diff": m, "ci_lo": lo, "ci_hi": hi,
                           "n_languages_k64_larger": int(((sub[cols[0]] - sub[cols[1]]) > 0).sum())})
    _write(pd.DataFrame(sm), out / "e_paired_summary.csv")
    if q1_controls:
        q1 = json.load(open(q1_controls))["languages"]
        fl_ids = np.nonzero(feature_cos2(Wu, Vg[:, :1]) > COS2_FLAG)[0]
        rq = []
        for l, v in q1.items():
            for kind in ("group", "nm64", "rand64"):
                sets = [v[kind]] if kind == "group" else v[kind]
                for r, hit in enumerate(flagged_in_sets(sets, fl_ids)):
                    rq.append({"language": l, "set": kind, "draw": r, "flagged_features_contained": ";".join(map(str, hit)), "n_flagged": len(hit)})
        _write(pd.DataFrame(rq), out / "q1_controls_flagged_features.csv")

    # --- leave-one-out / greedy leverage for the spans that overlap strongly with V1
    rl = []
    for l in langs:
        for n in ["k64span"] + ctrl_names:
            ix = fits["span_idx"][n][l]
            full = span_overlap_rows(W[ix], V1[l][:, :1])
            if full > 0.3:
                steps = greedy_leverage_removal(W, ix, V1[l][:, :1], max_remove=3)
                for s, (f, ov) in enumerate(steps):
                    rl.append({"language": l, "span": n, "step": s, "removed_feature": f if f is not None else "", "overlap_V1_after": ov,
                               "removed_cos2_V1": float(feature_cos2(Wu[f:f + 1], V1[l][:, :1])[0]) if f is not None else np.nan})
    _write(pd.DataFrame(rl), out / "a_leave_one_out.csv")
    return {"A": A, "B": B, "D": Dn, "E": E, "ident": ident, "dom": dom, "redraw_reproduces_manifest": check_equal, "max_principal_angle_diff": max(chk)}


def main(argv=None):
    import argparse
    import sys
    from pathlib import Path
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--job", required=True)
    ap.add_argument("--sae", required=True, help="params.npz of gemma-scope-2b-pt-res layer_12/width_16k/average_l0_82")
    ap.add_argument("--selectivity", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--q1-controls", default=None, help="optional controls_q1.json (Q1-E sets) to list which flagged features its norm-matched controls contain")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    run(a.job, a.sae, a.selectivity, a.manifest, a.out, a.n_boot, q1_controls=a.q1_controls)


if __name__ == "__main__":
    main()
