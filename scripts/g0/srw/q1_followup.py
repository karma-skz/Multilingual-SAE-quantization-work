"""SRW Q1: CPU follow-ups 1-4 of the Opus verdict (out/srw/q1_opus_verdict.md, 'Follow-ups'). Exploratory unless stated; never used to change a pre-registered verdict.

  1  language-cluster bootstrap CIs (resample the languages with replacement, B draws, fixed seed 1 = `RULES.seed_language`) of every H-Q1 contrast and of sensitivity B (group - nm64 on all 27 languages, on the
     22 languages with a clean nm64 draw, with all draws / clean draws only). The pre-registered Holm p-values resample sentences with the 27 languages held fixed; these intervals do not. Also the number of
     languages with a positive contrast and the leave-one-language-out range of the macro contrast.
  2  paired INT-vs-ISO bootstrap (two-stage cluster bootstrap on the same draws, seed 2 = `RULES.seed_geometry`) for cos(dr, dx) (`cos_r_x`), |dr|^2/|dx|^2 (`s_r_pool`) and phi_flip (median and pooled) from geometry_*.pt.
  3  Spearman correlation (percentile CI over a language bootstrap, seed 5) of the per-language group share, share per R^2 and group-minus-nm64 with the quantization gap and with the Q2 whole-residual share
     (`out/srw/q2_lowrank/restoration_by_language.csv`, config rescue_full).
  4  R^2-based share-per-unit tables: share / R^2 (R^2 = 1 - sum|dx - delta|^2 / sum|dx|^2) per configuration (macro, 27 languages) and per language for the language group and the controls.
     share / R^2 is left empty where R^2 <= 0 (the patch does not reduce the residual error) and flagged `r2_small` where R^2 < 0.01 (the ratio is then unstable).

  python -m srw.q1_followup --job-dir <transfer_runs/srw-q1-...> --out out/srw/q1_followup [--q1-restoration out/srw/q1_restoration] [--q2 out/srw/q2_lowrank]"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import phase1_func_analysis as fa  # noqa: E402
from srw import e1_amplification as e1m  # noqa: E402
from srw import gap_stats as gs  # noqa: E402
from srw import q1_analysis as an  # noqa: E402
from srw import q1_sensitivity as sens  # noqa: E402

SEED_CLUSTER = an.RULES.seed_language          # 1
SEED_GEOMETRY = an.RULES.seed_geometry         # 2
SEED_SPEARMAN = 5
ISO_STATS = ("cos_r_x", "s_r_pool", "phi_flip", "phi_flip_pool")
R2_SMALL = 0.01
# the 7 contrasts of the pre-registered Holm family H-Q1 as (config of A, config of B); the configurations of the controls are lists of the three draws
CONFIG_OF = {"span": "span", "all": "all", "haar0": "haar0", "rdict": "rdict", "amp": "amp", "group": "rescue_K64@{code}",
             "nm64": tuple(f"nm64_{r}@{{code}}" for r in range(3)), "rand64": tuple(f"rand64_{r}@{{code}}" for r in range(3)), "act": tuple(f"rescuectrl{r}_K64@{{code}}" for r in range(3))}
FAMILY_OF = {"span": "span", "all": "bounds", "haar0": "random", "rdict": "random", "amp": "codes", "group": "controls", "nm64": "controls", "rand64": "controls", "act": "controls"}


# ---------------------------------------------------------------------------------------------- 1
def cluster_contrast(points_a, points_b, B=2000, seed=SEED_CLUSTER, level=0.95):
    """Language-cluster bootstrap of the macro contrast mean_l(a_l - b_l) over the languages defined (not None) in both dicts. -> {point, lo, hi, p, n_languages, n_positive, loo_min, loo_max, languages, B, seed}."""
    langs = [c for c in points_a if points_a[c] is not None and points_b.get(c) is not None]
    if not langs:
        raise ValueError("no language is defined in both tables")
    d = np.array([points_a[c] - points_b[c] for c in langs], dtype=np.float64)
    k = len(d)
    rng = np.random.default_rng(seed)
    s = np.array([d[rng.integers(0, k, k)].mean() for _ in range(B)])
    lo, hi = e1m.pct_ci(s, level)
    loo = [float(np.delete(d, i).mean()) for i in range(k)] if k > 1 else [float(d.mean())]
    return {"point": float(d.mean()), "lo": lo, "hi": hi, "p": e1m.boot_p_two_sided(s, 0.0), "n_languages": k, "n_positive": int((d > 0).sum()), "loo_min": min(loo), "loo_max": max(loo),
            "languages": langs, "B": B, "seed": seed}


def per_language_points(run_q, run_fp, cfg, D, languages=None):
    """{language: share point or None}; `cfg` is a config string/list with `{code}` or a callable code -> config."""
    languages = list(languages) if languages is not None else list(run_q.languages)
    out = {}
    for c in languages:
        spec = cfg(c) if callable(cfg) else cfg
        sh = gs.share_table(run_q, run_fp, spec, languages=[c], D=D)["languages"][c]["share"]
        out[c] = None if sh is None else sh["point"]
    return out


def sensitivity_b_cluster(B, B_boot=2000, seed=SEED_CLUSTER):
    """Language-cluster CI of the three variants of `q1_sensitivity.group_minus_nm64` (its output `B`). -> rows (variant, n_languages, group_share, nm64_share, point, lo, hi, p, n_positive, loo_min, loo_max, languages)."""
    rows = []
    pl = B["per_language"]
    for name, key in (("all_draws", "nm64_all"), ("restricted_all_draws", "nm64_all"), ("clean_only", "nm64_clean")):
        langs = B[name]["languages"]
        r = cluster_contrast({c: pl[c]["group"] for c in langs}, {c: pl[c][key] for c in langs}, B=B_boot, seed=seed)
        rows.append({"variant": name, "n_languages": r["n_languages"], "group_share": float(np.mean([pl[c]["group"] for c in langs])), "nm64_share": float(np.mean([pl[c][key] for c in langs])),
                     "point": r["point"], "lo": r["lo"], "hi": r["hi"], "p": r["p"], "n_positive": r["n_positive"], "loo_min": r["loo_min"], "loo_max": r["loo_max"], "languages": ";".join(r["languages"])})
    return rows


# ---------------------------------------------------------------------------------------------- 2
def paired_iso_rows(geos, stats=ISO_STATS, B=2000, seed=SEED_GEOMETRY):
    """Paired INT - ISO macro difference (`q1_analysis.paired_macro_diff`) for each state INT4/INT6 whose ISO control is present. Rows: state, iso_state, stat, int_macro, iso_macro, point, lo, hi, B, seed."""
    from srw import q1_geometry as qg
    rows = []
    for s, t in an.ISO_OF.items():
        if s not in geos or t not in geos:
            continue
        for st in stats:
            d = an.paired_macro_diff(geos[s], geos[t], st, B=B, seed=seed)
            rows.append({"state": s, "iso_state": t, "stat": st, "int_macro": qg.aggregate(geos[s], st, B=1, seed=seed)["macro"], "iso_macro": qg.aggregate(geos[t], st, B=1, seed=seed)["macro"],
                         "point": d["point"], "lo": d["lo"], "hi": d["hi"], "B": B, "seed": seed})
    return rows


# ---------------------------------------------------------------------------------------------- 3
def spearman_boot(x, y, B=2000, seed=SEED_SPEARMAN, level=0.95):
    """Spearman rho over the languages defined in both dicts; p = scipy's asymptotic p-value; CI = percentile interval of rho over a language bootstrap (degenerate resamples are dropped). -> {rho, p, lo, hi, n}."""
    from scipy import stats
    langs = [c for c in x if x[c] is not None and y.get(c) is not None]
    xa, ya = np.array([x[c] for c in langs], dtype=np.float64), np.array([y[c] for c in langs], dtype=np.float64)
    rho, p = stats.spearmanr(xa, ya)
    rng = np.random.default_rng(seed)
    n = len(langs)
    s = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if np.ptp(xa[i]) == 0 or np.ptp(ya[i]) == 0:
            continue
        s.append(stats.spearmanr(xa[i], ya[i])[0])
    lo, hi = e1m.pct_ci(np.array(s), level) if s else (float("nan"), float("nan"))
    return {"rho": float(rho), "p": float(p), "lo": lo, "hi": hi, "n": n}


# ---------------------------------------------------------------------------------------------- 4
def per_unit(share, r2, energy=None):
    """share per R^2 (None unless R^2 > 0, flag `r2_small` where R^2 < 0.01) and, if given, share per energy."""
    ok = share is not None and r2 is not None and r2 > 0
    return {"share_per_r2": float(share / r2) if ok else None, "r2_small": bool(r2 is not None and r2 < R2_SMALL),
            "share_per_energy": float(share / energy) if share is not None and energy not in (None, 0) and energy > 0 else None}


def energy_r2_language(run, code, cfg):
    """(energy captured, R^2) of a configuration on one language, mean over draws; (None, None) if the statistics are missing."""
    return sens.energy_r2(run, code, cfg)


# ---------------------------------------------------------------------------------------------- CLI
def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _csv(path, rows, fields=None):
    rows = list(rows)
    fields = fields or (list(rows[0]) if rows else [])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})


def _read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _fl(v):
    return None if v in ("", None) else float(v)


def main(argv=None):
    import torch
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--job-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--q1-restoration", default="out/srw/q1_restoration")
    ap.add_argument("--q2", default="out/srw/q2_lowrank")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args(argv)
    job, out = Path(a.job_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    q1r, q2 = Path(a.q1_restoration), Path(a.q2)
    fp = fa.Run.from_file(job / "restore_FP_none.pt")
    n = len(next(iter(fp.ids.values())))
    D = fa.draws(n, a.boot, 0)
    controls = json.loads((job / "controls_q1.json").read_text())
    bounds = fa.Run.from_file(job / "restore_INT4_bounds.pt")
    runs = {fam: (bounds if fam == "bounds" else fa.Run.from_file(job / f"restore_INT4_{fam}.pt")) for fam in ("bounds", "codes", "span", "random", "controls")}
    langs = list(bounds.languages)

    # per-language share points (recomputed from the job files, cross-checked against the pipeline CSV)
    P = {k: per_language_points(runs[FAMILY_OF[k]], fp, spec, D, langs) for k, spec in CONFIG_OF.items()}
    csv_rows = [r for r in _read(q1r / "restoration_by_language.csv") if r["precision"] == "INT4"]
    gap = {r["language"]: _fl(r["gap"]) for r in csv_rows if r["config"] == "all"}
    for k, v in P.items():
        ref = {r["language"]: _fl(r["share"]) for r in csv_rows if r["config"] == k}
        bad = [c for c in langs if (ref[c] is None) != (v[c] is None) or (v[c] is not None and abs(v[c] - ref[c]) > 1e-9)]
        if bad:
            raise SystemExit(f"per-language share of {k} differs from {q1r}/restoration_by_language.csv for {bad}")

    # 1. cluster CIs
    pairs = {"span-all": ("span", "all"), "span-haar0": ("span", "haar0"), "span-rdict": ("span", "rdict"), "amp-all": ("amp", "all"), "group-nm64mean": ("group", "nm64"),
             "group-rand64mean": ("group", "rand64"), "group-actmean": ("group", "act")}
    pip = {r["contrast"]: r for r in _read(q1r / "contrasts.csv")}
    rows1 = []
    for name, (x, y) in pairs.items():
        r = cluster_contrast(P[x], P[y], B=a.boot, seed=SEED_CLUSTER)
        if abs(r["point"] - float(pip[name]["point"])) > 1e-9:
            raise SystemExit(f"contrast {name}: language-mean point {r['point']} differs from the pipeline point {pip[name]['point']}")
        rows1.append({"contrast": name, "point": r["point"], "cluster_lo": r["lo"], "cluster_hi": r["hi"], "cluster_p": r["p"], "n_languages": r["n_languages"], "n_positive": r["n_positive"],
                      "loo_min": r["loo_min"], "loo_max": r["loo_max"], "sentence_lo": float(pip[name]["lo"]), "sentence_hi": float(pip[name]["hi"]), "p_holm_sentence": float(pip[name]["p_holm"]),
                      "B": a.boot, "seed": SEED_CLUSTER})
    _csv(out / "cluster_contrasts.csv", rows1)
    Bsens = sens.group_minus_nm64(runs["controls"], fp, controls, sens.FLAGGED, D)
    rows1b = sensitivity_b_cluster(Bsens, B_boot=a.boot, seed=SEED_CLUSTER)
    for r in rows1b:
        r["B"], r["seed"] = a.boot, SEED_CLUSTER
        r["sentence_lo"], r["sentence_hi"] = Bsens[r["variant"]]["lo"], Bsens[r["variant"]]["hi"]
    _csv(out / "cluster_sensitivity_b.csv", rows1b)

    # 4. R^2-based share per unit: per language for group / controls, macro for all configurations
    lang_rows, R = [], {}
    for k in ("group", "nm64", "act", "rand64"):
        for c in langs:
            spec = CONFIG_OF[k]
            e, r2 = energy_r2_language(runs["controls"], c, spec)
            R[(k, c)] = (e, r2)
            lang_rows.append({"config": k, "language": c, "share": P[k][c], "energy": e, "r2": r2, **per_unit(P[k][c], r2, e)})
    _csv(out / "share_per_r2_by_language.csv", lang_rows)
    macro_share = {r["config"]: _fl(r["share"]) for r in _read(q1r / "restoration_macro.csv") if r["precision"] == "INT4"}
    E = sens.energy_table(runs, fp, {k: macro_share[k] for k in sens.ENERGY_CONFIGS}, langs)
    _csv(out / "share_per_r2_macro.csv", [{**r, **per_unit(r["share"], r["r2"], r["energy"])} for r in E],
         ["config", "family", "n_languages", "share", "energy", "r2", "share_per_energy", "share_per_r2", "r2_small"])

    # 3. Spearman
    q2full = {r["language"]: _fl(r["share"]) for r in _read(q2 / "restoration_by_language.csv") if r["config"] == "rescue_full"}
    G = {c: P["group"][c] for c in langs}
    gmn = {c: None if P["group"][c] is None or P["nm64"][c] is None else P["group"][c] - P["nm64"][c] for c in langs}
    gpr2 = {c: per_unit(P["group"][c], R[("group", c)][1])["share_per_r2"] for c in langs}
    gpe = {c: per_unit(P["group"][c], R[("group", c)][1], R[("group", c)][0])["share_per_energy"] for c in langs}
    gen = {c: R[("group", c)][0] for c in langs}
    x_vars = {"group_share": G, "group_share_per_r2": gpr2, "group_share_per_energy": gpe, "group_minus_nm64": gmn}
    y_vars = {"gap_int4": gap, "q2_whole_residual_share": q2full, "group_energy": gen}
    rows3 = []
    for xn, xv in x_vars.items():
        for yn, yv in y_vars.items():
            if yn != "group_energy" or xn == "group_share":
                rows3.append({"x": xn, "y": yn, **spearman_boot(xv, yv, B=a.boot, seed=SEED_SPEARMAN), "B": a.boot, "seed": SEED_SPEARMAN})
    _csv(out / "spearman_exploratory.csv", rows3)
    _csv(out / "per_language_inputs.csv", [{"language": c, "gap_int4": gap[c], "q2_whole_residual_share": q2full.get(c), "group_share": G[c], "nm64_share": P["nm64"][c], "group_minus_nm64": gmn[c],
                                            "group_energy": gen[c], "group_r2": R[("group", c)][1], "group_share_per_r2": gpr2[c], "group_share_per_energy": gpe[c]} for c in langs])

    # 2. paired INT vs ISO
    geos = {st: torch.load(job / f"geometry_{st}.pt", weights_only=False, map_location="cpu") for st in ("INT4", "ISO4", "INT6", "ISO6") if (job / f"geometry_{st}.pt").exists()}
    rows2 = paired_iso_rows(geos, B=a.boot, seed=SEED_GEOMETRY)
    _csv(out / "iso_paired.csv", rows2)

    summary = {"cluster_contrasts": rows1, "cluster_sensitivity_b": rows1b, "iso_paired": rows2, "spearman": rows3, "n_boot": a.boot, "seeds": {"cluster": SEED_CLUSTER, "geometry": SEED_GEOMETRY, "spearman": SEED_SPEARMAN},
               "note": "exploratory follow-ups of out/srw/q1_opus_verdict.md; the pre-registered verdicts are unchanged"}
    (out / "followup_summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True, default=float) + "\n")
    inputs = {p.name: _sha(p) for p in sorted(job.glob("restore_*.pt")) + [job / "controls_q1.json"] + sorted(job.glob("geometry_*.pt"))}
    inputs.update({f"q1_restoration/{p}": _sha(q1r / p) for p in ("restoration_by_language.csv", "restoration_macro.csv", "contrasts.csv")})
    inputs["q2_lowrank/restoration_by_language.csv"] = _sha(q2 / "restoration_by_language.csv")
    (out / "provenance.json").write_text(json.dumps({"job_dir": str(job), "job_id": "120402", "input_sha256": inputs, "code_sha256": {"q1_followup.py": _sha(Path(__file__)), "q1_sensitivity.py": _sha(Path(sens.__file__)),
                                                     "q1_analysis.py": _sha(Path(an.__file__)), "gap_stats.py": _sha(Path(gs.__file__))}, "n_boot": a.boot,
                                                     "seeds": {"cluster": SEED_CLUSTER, "geometry": SEED_GEOMETRY, "spearman": SEED_SPEARMAN, "sentence_draws": 0},
                                                     "command": "cd scripts/g0 && ../../.venv/bin/python -m srw.q1_followup --job-dir <job> --out ../../out/srw/q1_followup --q1-restoration ../../out/srw/q1_restoration --q2 ../../out/srw/q2_lowrank"},
                                                    indent=1, sort_keys=True) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
