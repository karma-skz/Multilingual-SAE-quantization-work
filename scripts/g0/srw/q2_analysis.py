"""SRW WP6 (Q2 analysis, CPU): tables and the pre-registered decision rules of spec 4.1 from the files of job J2. NO verdict prose: `report.md` is written by the analyst (Opus) against these tables.

Inputs (job directory): `restore_FP_none.pt`, `restore_INT4_q2_{bounds,mean,ridge,rrr,oracle,spans}.pt` (`func_lm_eval` format), `q2_fits.pt`, `fit_diagnostics.json`, `meta_q2.json`.
Outputs (`out/srw/q2_lowrank/`): `restoration_macro.csv`, `restoration_by_language.csv`, `contrasts.csv` (H-Q2 with Holm, then descriptive contrasts), `decision.json`, `predictions.csv`, `principal_angles.csv`, `fit_cv.csv`,
`heldout_r2.csv`, `provenance.json` (sha256 of every input and output file).

Statistics are `gap_stats` (= `phase1_func_analysis.rescue_effect`): sentence-position bootstrap with the same 2000 draws for every configuration (paired contrasts), language-cluster CI next to it, shares only for languages whose
gap lower bound exceeds 0.02 nats/token. Oracle configurations (FP residual needed at test time) and predictive ones (x_q only) are labelled in the `kind` column and never pooled."""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import phase1_func_analysis as fa  # noqa: E402
from srw import common as cm  # noqa: E402
from srw import gap_stats as gs  # noqa: E402
from srw import q2_fit as qf  # noqa: E402

GROUPS = ("bounds", "mean", "ridge", "rrr", "oracle", "spans")
DELTA = 0.03                       # spec 4.1: the margin of C2.1 and C2.3
K_LOW, K_ORACLE = 2, 8
# (name, point-range low, high, extra) of the pre-registered predictions (spec 4.1), checked mechanically
PREDICTIONS = (("mean_global", 0.02, 0.05), ("rrr_global_k8", 0.10, 0.20), ("rrr_lang_k8", 0.15, 0.30), ("rrr_lang_k2", 0.10, 0.20), ("k64span", None, 0.05))


# ------------------------------------------------------------------------------------------------ decision rules (spec 4.1)
def decide_q2(c21, c22, c23, delta=DELTA):
    """The pre-registered outcome rules. Each contrast is a dict with `point`, `lo`, `hi` (95 % bootstrap interval of the paired contrast):
      each contrast also carries `reject` (Holm, family H-Q2); C2.1 supported iff d1 >= delta and lo > 0 and reject; C2.2 supported iff lo > 0 and reject; C2.3 'aligned' iff d3 >= delta and lo > 0 and reject, 'not_aligned' iff hi < delta, else 'inconclusive'.
    -> {c21, c22, c23 (labels), wording (list of outcome keys, all that apply), title_flag (C2.3 aligned: the title and C2 must change)}.
    Outcome keys: `language_specific_lowrank_not_in_features` (C2.1 and C2.2 supported, C2.3 not aligned), `no_language_conditional_structure` (C2.1 not supported), `high_dimensional_token_specific` (C2.2 not supported),
    `aligned_with_language_features` (C2.3 aligned), `c21_c22_supported_alignment_inconclusive` (the two supported, C2.3 inconclusive)."""
    for n, c in (("C2.1", c21), ("C2.2", c22), ("C2.3", c23)):
        if any(c.get(k) is None or not np.isfinite(c[k]) for k in ("point", "lo", "hi")):
            raise ValueError(f"{n}: contrast not defined")
    s1 = bool(c21["point"] >= delta and c21["lo"] > 0 and c21["reject"])      # D-3 (2026-12-08): CI rule AND Holm reject
    s2 = bool(c22["lo"] > 0 and c22["reject"])
    if c23["point"] >= delta and c23["lo"] > 0 and c23["reject"]:
        a3 = "aligned"
    elif c23["hi"] < delta:
        a3 = "not_aligned"
    else:
        a3 = "inconclusive"
    w = []
    if s1 and s2 and a3 == "not_aligned":
        w.append("language_specific_lowrank_not_in_features")
    if not s1:
        w.append("no_language_conditional_structure")
    if not s2:
        w.append("high_dimensional_token_specific")
    if a3 == "aligned":
        w.append("aligned_with_language_features")
    if s1 and s2 and a3 == "inconclusive":
        w.append("c21_c22_supported_alignment_inconclusive")
    return {"c21": "supported" if s1 else "not_supported", "c22": "supported" if s2 else "not_supported", "c23": a3, "wording": w, "title_flag": a3 == "aligned", "delta": delta}


# ------------------------------------------------------------------------------------------------ loading
def load_runs(job_dir):
    """-> (run_fp, run_q): the FP baseline run and ONE INT4 run holding the configurations of every group file (the `none` NLL of all files must be identical, checked)."""
    import torch
    job = Path(job_dir)
    fp = fa.Run.from_file(job / "restore_FP_none.pt")
    items, stats, fid, first = {}, {}, {}, None
    for g in GROUPS:
        p = job / f"restore_INT4_q2_{g}.pt"
        if not p.exists():
            raise FileNotFoundError(p)
        d = torch.load(p, weights_only=False)
        if first is None:
            first = d
        elif d["ids"] != first["ids"] or d["languages"] != first["languages"]:
            raise ValueError(f"{p.name}: another sentence set or language order than the first group file")
        for k, v in d["items"].items():
            v = {"nll": v["nll"].numpy(), "ntok": v["ntok"].numpy()}
            if k in items:
                if not (np.array_equal(items[k]["nll"], v["nll"]) and np.array_equal(items[k]["ntok"], v["ntok"])):
                    raise ValueError(f"{p.name}: item {k} differs from the same item of another group file (the INT4 baseline must be identical)")
            else:
                items[k] = v
        stats.update(d["stats"])
        fid = fid or d["fidelity"]
    return fp, fa.Run("INT4", items, stats, fid, first["languages"], first["ids"])


def classify(name):
    if name.startswith(("mean_", "ridge_", "rrr_")):
        return "predictive"
    if name.startswith("rescue_"):
        return "reference"
    return "oracle"


def config_names(run_q):
    """Configurations of the run as table names: per-language names get a `{code}` placeholder (`rescue_K64@{code}`), control spans are also offered as their mean `ctrlspan_mean` (list of names)."""
    lang0 = run_q.languages[0]
    out = {}
    for n in run_q.configs_on(lang0):
        key = n.replace(f"@{lang0}", "@{code}") if n.endswith(f"@{lang0}") else n
        out[key] = key
    ctrl = sorted(n for n in out if re.fullmatch(r"ctrlspan\d+", n))
    if ctrl:
        out["ctrlspan_mean"] = ctrl
    return out


# ------------------------------------------------------------------------------------------------ tables
def share_tables(run_q, run_fp, names, D):
    return {name: gs.share_table(run_q, run_fp, cfg, D=D) for name, cfg in names.items()}


def macro_rows(tables, run_q, floor=None):
    rows = []
    for name, t in tables.items():
        m, cl = t["macro"], gs.cluster_ci(t)
        defined = t["defined"]
        rec = float(np.mean([t["languages"][c]["rec"]["point"] for c in defined])) if defined else float("nan")
        row = {"config": name, "kind": classify(name), "n_languages": len(defined), "macro_share": m["point"] if m else np.nan, "ci_lo": m["lo"] if m else np.nan, "ci_hi": m["hi"] if m else np.nan,
               "lang_cluster_lo": cl["lo"] if cl else np.nan, "lang_cluster_hi": cl["hi"] if cl else np.nan, "mean_rec_nats_per_token": rec}
        if floor is not None:
            row["within_ulp_floor"] = bool(abs(rec) <= floor)
        rows.append(row)
    return pd.DataFrame(rows)


def by_language_rows(tables):
    rows = []
    for name, t in tables.items():
        for c, e in t["languages"].items():
            s = e["share"]
            rows.append({"config": name, "language": c, "gap_nats_per_token": e["gap"]["point"], "rec_nats_per_token": e["rec"]["point"], "share_defined": s is not None,
                         "share": s["point"] if s else np.nan, "share_lo": s["lo"] if s else np.nan, "share_hi": s["hi"] if s else np.nan})
    return pd.DataFrame(rows)


def weighted_contrast(t1, t2, w):
    """macro(c1) - w * macro(c2) on the same draws (C2.2 uses w = 0.5): point, percentile CI, two-sided bootstrap p."""
    gs._check_paired(t1, t2)
    m1, m2 = t1["macro"], t2["macro"]
    return gs._summ(m1["point"] - w * m2["point"], m1["samples"] - w * m2["samples"])


def primary_contrasts(tables, k_low=K_LOW, k_oracle=K_ORACLE):
    """The Holm family H-Q2 (spec 4.1) with Holm-adjusted p: C2.1 d1, C2.2 d2, C2.3 d3."""
    need = [f"rrr_lang_k{k_low}", f"rrr_global_k{k_low}", f"oracle_lang_k{k_oracle}", "rescue_full", "k64span", "ctrlspan_mean"]
    missing = [n for n in need if n not in tables]
    if missing:
        raise KeyError(f"configurations missing for the primary contrasts: {missing}")
    fam = {"C2.1": gs.contrast(tables[f"rrr_lang_k{k_low}"], tables[f"rrr_global_k{k_low}"]),
           "C2.2": weighted_contrast(tables[f"oracle_lang_k{k_oracle}"], tables["rescue_full"], 0.5),
           "C2.3": gs.contrast(tables["k64span"], tables["ctrlspan_mean"])}
    return gs.holm_family(fam)


def descriptive_contrasts(tables, ranks):
    """Pre-declared but outside the Holm family (descriptive): language-conditioning, rank and subspace comparisons."""
    pairs = [("mean_lang - mean_global", "mean_lang", "mean_global")]
    for k in ranks:
        pairs += [(f"rrr_lang_k{k} - rrr_global_k{k}", f"rrr_lang_k{k}", f"rrr_global_k{k}"), (f"oracle_lang_k{k} - oracle_global_k{k}", f"oracle_lang_k{k}", f"oracle_global_k{k}")]
    pairs += [("ridge_lang - ridge_global", "ridge_lang", "ridge_global"), ("rrr_lang_k64 - rrr_lang_k8 (overfitting check)", "rrr_lang_k64", "rrr_lang_k8"),
              ("k64span - randsub_k64", "k64span", "randsub_k64"), ("rrr_lang_k8 - randsub_k8", "rrr_lang_k8", "randsub_k8"), ("oracle_lang_k8 - k64span", "oracle_lang_k8", "k64span")]
    rows = {}
    for label, a, b in pairs:
        if a in tables and b in tables:
            rows[label] = gs.contrast(tables[a], tables[b])
    return rows


def contrast_rows(primary, desc, decision):
    rows = []
    for n, c in primary.items():
        rows.append({"family": "H-Q2", "contrast": n, "definition": {"C2.1": "share(rrr_lang_k2) - share(rrr_global_k2)", "C2.2": "share(oracle_lang_k8) - 0.5 x share(rescue_full)",
                     "C2.3": "share(k64span) - mean_r share(ctrlspan_r)"}[n], "point": c["point"], "ci_lo": c["lo"], "ci_hi": c["hi"], "p": c["p"], "p_holm": c["p_holm"], "holm_reject": c["reject"],
                     "rule_label": decision[n.replace(".", "").lower()]})
    for n, c in desc.items():
        rows.append({"family": "descriptive", "contrast": n, "definition": n, "point": c["point"], "ci_lo": c["lo"], "ci_hi": c["hi"], "p": c["p"], "p_holm": np.nan, "holm_reject": np.nan, "rule_label": ""})
    return pd.DataFrame(rows)


def prediction_rows(tables):
    """The pre-registered point predictions of spec 4.1, checked mechanically (no wording)."""
    def pt(n):
        return tables[n]["macro"]["point"] if n in tables and tables[n]["macro"] else np.nan
    rows = []
    for name, lo, hi in PREDICTIONS:
        v = pt(name)
        ok = bool(np.isfinite(v) and (lo is None or v >= lo) and (hi is None or v <= hi))
        rows.append({"prediction": f"share({name}) in [{lo if lo is not None else '-inf'}, {hi}]", "observed": v, "range_lo": lo, "range_hi": hi, "within": ok})
    rows.append({"prediction": "share(mean_lang) >= share(mean_global)", "observed": pt("mean_lang") - pt("mean_global"), "range_lo": 0.0, "range_hi": None, "within": bool(pt("mean_lang") >= pt("mean_global"))})
    rows.append({"prediction": "share(rrr_lang_k2) - share(rrr_global_k2) >= 0.03", "observed": pt("rrr_lang_k2") - pt("rrr_global_k2"), "range_lo": 0.03, "range_hi": None,
                 "within": bool(pt("rrr_lang_k2") - pt("rrr_global_k2") >= 0.03)})
    rows.append({"prediction": "share(k64span) <= share(ctrlspan_mean)", "observed": pt("k64span") - pt("ctrlspan_mean"), "range_lo": None, "range_hi": 0.0, "within": bool(pt("k64span") <= pt("ctrlspan_mean"))})
    return pd.DataFrame(rows)


def heldout_r2_rows(run_q):
    """Held-out activation-space R^2 = 1 - sum|dx - delta|^2 / sum|dx|^2 per configuration and language (engine sums on devtest), plus pooled over languages."""
    rows = []
    cfgs = sorted({k.split("|", 1)[1] for k in run_q.stats if k.split("|", 1)[1] != "none"})
    for n in cfgs:
        r2s, num, den = [], 0.0, 0.0
        for c in run_q.languages:
            s = run_q.stats.get(f"{c}|{n}")
            if s is None or not s.get("sum_dx2"):
                continue
            r2 = 1.0 - s["sum_resid2"] / s["sum_dx2"]
            rows.append({"config": n, "kind": classify(n), "language": c, "sum_dx2": s["sum_dx2"], "sum_resid2": s["sum_resid2"], "sum_delta2": s["sum_delta2"], "r2": r2})
            r2s.append(r2); num += s["sum_resid2"]; den += s["sum_dx2"]
        if r2s:
            rows.append({"config": n, "kind": classify(n), "language": "MACRO_MEAN", "sum_dx2": den, "sum_resid2": num, "sum_delta2": np.nan, "r2": float(np.mean(r2s))})
            rows.append({"config": n, "kind": classify(n), "language": "POOLED", "sum_dx2": den, "sum_resid2": num, "sum_delta2": np.nan, "r2": 1.0 - num / den})
    return pd.DataFrame(rows)


def principal_angle_rows(state, ks=(1, 2, 8, 64)):
    """Overlap ov(A, B) = |U_A^T U_B|_F^2 / min(k_A, k_B) of the language's oracle damage subspace V_k (and the predictive RRR subspace U_k) with its K64 decoder span, its control spans, and the expected
    value for random subspaces max(k_A, k_B) / d. `ctrl_mean` is the mean over the control spans."""
    spans = state["span_basis_float32"]
    ctrl = sorted(n for n in spans if n.startswith("ctrlspan"))
    rows = []
    for c in state["languages"]:
        Q = {n: spans[n][c].astype(np.float64) for n in spans}
        for kind, getter in (("oracle_V", lambda k: state["oracle"]["lang"][c][:, :k]), ("rrr_U", lambda k: state["lang"][c]["models"][f"rrr_k{k}"]["U"])):
            for k in ks:
                try:
                    A = np.asarray(getter(k), dtype=np.float64)
                except KeyError:
                    continue
                if A.shape[1] < k:
                    continue
                d = A.shape[0]
                ov_k = qf.subspace_overlap(A, Q["k64span"])
                ov_c = [qf.subspace_overlap(A, Q[n]) for n in ctrl]
                rows.append({"language": c, "subspace": kind, "k": k, "overlap_k64span": ov_k, **{f"overlap_{n}": v for n, v in zip(ctrl, ov_c)}, "overlap_ctrl_mean": float(np.mean(ov_c)) if ov_c else np.nan,
                             "max_cosine_k64span": float(qf.principal_cosines(A, Q["k64span"]).max()), "random_expectation": max(k, Q["k64span"].shape[1]) / d, "span_rank": int(Q["k64span"].shape[1])})
    return pd.DataFrame(rows)


def fit_cv_rows(state):
    df = pd.DataFrame(state["cv_table"])
    df["cv_r2"] = 1.0 - df["cv_mse"] / df["cv_energy"]
    return df


# ------------------------------------------------------------------------------------------------ driver
def analyse(run_fp, run_q, state, out_dir, ranks=(1, 2, 8, 64), floor=None, n_boot=gs.N_BOOT, seed=0):
    """Compute and write every table; -> {"macro", "by_language", "contrasts", "decision", "predictions", "angles", "cv", "r2", "tables"}."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    names = config_names(run_q)
    D = fa.draws(len(next(iter(run_fp.ids.values()))), n_boot, seed)
    tables = share_tables(run_q, run_fp, names, D)
    primary = primary_contrasts(tables)
    dec_in = {k: v for k, v in primary.items()}
    decision = decide_q2(primary["C2.1"], primary["C2.2"], primary["C2.3"])
    decision["holm_reject"] = {k: v["reject"] for k, v in primary.items()}
    decision["c2_1_c2_2_c2_3_points"] = {k: {"point": v["point"], "lo": v["lo"], "hi": v["hi"], "p_holm": v["p_holm"]} for k, v in dec_in.items()}
    res = {"tables": tables, "macro": macro_rows(tables, run_q, floor), "by_language": by_language_rows(tables), "contrasts": contrast_rows(primary, descriptive_contrasts(tables, ranks), decision),
           "decision": decision, "predictions": prediction_rows(tables), "angles": principal_angle_rows(state), "cv": fit_cv_rows(state), "r2": heldout_r2_rows(run_q)}
    for key, f in (("macro", "restoration_macro.csv"), ("by_language", "restoration_by_language.csv"), ("contrasts", "contrasts.csv"), ("predictions", "predictions.csv"), ("angles", "principal_angles.csv"),
                   ("cv", "fit_cv.csv"), ("r2", "heldout_r2.csv")):
        res[key].to_csv(out / f, index=False)
    (out / "decision.json").write_text(json.dumps(decision, indent=1, default=float) + "\n")
    return res


def provenance(job_dir, out_dir):
    job, out = Path(job_dir), Path(out_dir)
    inp = sorted(p for p in job.iterdir() if p.is_file() and not p.name.startswith("."))
    keep = [p for p in inp if p.suffix in (".pt", ".json")]
    prov = {"job_dir": str(job), "inputs": {p.name: cm._sha_file(p) for p in keep}, "outputs": {p.name: cm._sha_file(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != "provenance.json"},
            "spec_sha256": cm.spec_sha256(), "code_sha256": {k: v for k, v in cm.code_sha256s().items() if "q2" in k or "gap_stats" in k}}
    meta = job / "meta_q2.json"
    if meta.exists():
        m = json.loads(meta.read_text())
        prov["job_meta"] = {k: m.get(k) for k in ("slurm_job", "commit", "spec_sha256", "artifact_sha256", "fingerprint", "complete", "full_data", "wandb_run", "max_rss_gb")}
    (out / "provenance.json").write_text(json.dumps(prov, indent=1, default=str) + "\n")
    return prov


def run_analysis(job_dir, out_dir, floor=None, n_boot=gs.N_BOOT):
    import torch
    run_fp, run_q = load_runs(job_dir)
    state = torch.load(Path(job_dir) / "q2_fits.pt", weights_only=False)
    res = analyse(run_fp, run_q, state, out_dir, tuple(state.get("ranks", qf.RANKS)), floor, n_boot)
    provenance(job_dir, out_dir)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="Q2 analysis tables and decision rules (no verdict prose).")
    ap.add_argument("--job", required=True, help="fetched job directory, e.g. transfer_runs/srw-q2-<jobid>")
    ap.add_argument("--out", default=str(cm.REPO / "out/srw/q2_lowrank"))
    ap.add_argument("--floor", type=float, help="ulp-jitter floor in nats/token from job J1: configurations whose mean recovery lies within it are flagged `within_ulp_floor`")
    ap.add_argument("--n-boot", type=int, default=gs.N_BOOT)
    a = ap.parse_args(argv)
    res = run_analysis(a.job, a.out, a.floor, a.n_boot)
    print(json.dumps(res["decision"], indent=1, default=float))


if __name__ == "__main__":
    main()
