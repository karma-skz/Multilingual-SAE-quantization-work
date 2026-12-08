"""SRW Q1: pre-declared sensitivity analyses of spec section 9.1 (exploratory, outside the Holm family; reported next to the pre-registered results, never instead of them). CPU only.

  B  group-minus-nm64 restoration share without the nm64 control draws that contain a flagged dense feature (`FLAGGED`, from `out/srw/q2_english/q1_controls_flagged_features.csv`), on the SAME sentence draws as
     the pre-registered contrast: (i) all 3 draws, 27 languages (= the pre-registered contrast); (ii) only the languages that keep at least one clean draw, all draws; (iii) the same languages, clean draws only.
     A language whose three nm64 draws are all flagged is dropped from (ii) and (iii) and listed.
  A  energy against loss: per configuration the macro restoration share, the macro energy captured (sum |delta|^2 / sum |dx|^2), and the held-out R^2 (1 - sum |dx - delta|^2 / sum |dx|^2), plus the flip counts of
     the flagged features read from geometry_*.pt `flip_counts` (index 0 = F+, switched off by quantization = `cnt_off`; index 1 = F-, switched on = `cnt_on`).

  python -m srw.q1_sensitivity --job-dir <transfer_runs/srw-q1-...> --out out/srw/q1_sensitivity"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import phase1_func_analysis as fa  # noqa: E402
from srw import gap_stats as gs  # noqa: E402

FLAGGED = (1041, 6810, 4667, 1178)
ENERGY_CONFIGS = {"span": "span", "cospan": "cospan", "haar0": "haar0", "haar1": "haar1", "rdict": "rdict", "all": "all", "error": "error", "full": "full", "amp": "amp", "flip": "flip",
                  "group": "rescue_K64@{code}", "nm64": tuple(f"nm64_{r}@{{code}}" for r in range(3)), "act": tuple(f"rescuectrl{r}_K64@{{code}}" for r in range(3)),
                  "rand64": tuple(f"rand64_{r}@{{code}}" for r in range(3))}
FAMILY_OF = {"span": "span", "cospan": "span", "haar0": "random", "haar1": "random", "rdict": "random", "all": "bounds", "error": "bounds", "full": "bounds", "amp": "codes", "flip": "codes",
             "group": "controls", "nm64": "controls", "act": "controls", "rand64": "controls"}


# ---------------------------------------------------------------------------------------------- B
def draw_report(controls, flagged, which="nm64"):
    """-> {code: {"flagged": [features of the flagged set per draw], "clean": [draw indices without any flagged feature], "n_excluded": int}}."""
    fl = set(flagged)
    out = {}
    for code, e in controls["languages"].items():
        per = [sorted(fl & set(d)) for d in e[which]]
        out[code] = {"flagged": per, "clean": [r for r, f in enumerate(per) if not f], "n_excluded": sum(1 for f in per if f)}
    return out


def group_flagged(controls, flagged):
    fl = set(flagged)
    return {code: sorted(fl & set(e["group"])) for code, e in controls["languages"].items()}


def _table(per, D):
    defined = [c for c in per if per[c]["share"] is not None]
    return {"languages": per, "defined": defined, "macro": gs._macro(per, defined), "D": D}


def _per_language(run_q, run_fp, cfg_of, D):
    per = {}
    for code, cfg in cfg_of.items():
        per[code] = gs.share_table(run_q, run_fp, cfg, languages=[code], D=D)["languages"][code]
    return per


def _row(t):
    m = t["macro"]
    return {"languages": list(t["defined"]), "n_languages": len(t["defined"]), "share": m["point"], "share_lo": m["lo"], "share_hi": m["hi"]}


def group_minus_nm64(run_q, run_fp, controls, flagged, D):
    """Group minus nm64 macro share contrast in three variants (see module doc). Paired on the draws D."""
    rep = draw_report(controls, flagged, "nm64")
    langs = [c for c in run_q.languages if c in controls["languages"]]
    group = _per_language(run_q, run_fp, {c: f"rescue_K64@{c}" for c in langs}, D)
    nm_all = _per_language(run_q, run_fp, {c: [f"nm64_{r}@{c}" for r in range(3)] for c in langs}, D)
    kept = [c for c in langs if rep[c]["clean"]]
    nm_clean = _per_language(run_q, run_fp, {c: [f"nm64_{r}@{c}" for r in rep[c]["clean"]] for c in kept}, D)
    sub = lambda per, cs: {c: per[c] for c in cs}
    variants = {"all_draws": (langs, group, nm_all), "restricted_all_draws": (kept, group, nm_all), "clean_only": (kept, group, nm_clean)}
    out = {}
    for name, (cs, g, n) in variants.items():
        tg, tn = _table(sub(g, cs), D), _table(sub(n, cs), D)
        c = gs.contrast(tg, tn)
        out[name] = {"languages": list(cs), "group": _row(tg), "nm64": _row(tn), "point": c["point"], "lo": c["lo"], "hi": c["hi"], "p": c["p"], "dropped_languages": [x for x in langs if x not in cs]}
    out["per_language"] = {c: {"group": group[c]["share"]["point"], "nm64_all": nm_all[c]["share"]["point"], "nm64_clean": nm_clean[c]["share"]["point"] if c in nm_clean else None,
                              "n_clean_draws": len(rep[c]["clean"]), "flagged_per_draw": rep[c]["flagged"]} for c in langs}
    return out


# ---------------------------------------------------------------------------------------------- A
def _names(cfg, code):
    return [x.replace("{code}", code) for x in ([cfg] if isinstance(cfg, str) else list(cfg))]


def energy_r2(run, code, cfg):
    """-> (energy captured, held-out R^2) of a configuration on a language: mean over draws of sum_delta2/sum_dx2 and of 1 - sum_resid2/sum_dx2; None if the statistics are missing."""
    e, r = [], []
    for n in _names(cfg, code):
        s = run.stats.get(f"{code}|{n}")
        if s is None or not s.get("sum_dx2") or "sum_resid2" not in s:
            return None, None
        e.append(float(s["sum_delta2"]) / float(s["sum_dx2"])); r.append(1.0 - float(s["sum_resid2"]) / float(s["sum_dx2"]))
    return float(np.mean(e)), float(np.mean(r))


def energy_table(runs, fp, macro_share, languages):
    """runs {family: Run}; macro_share {config: share}. -> rows (config, family, share, energy, r2, share_per_energy) macro over `languages`."""
    rows = []
    for cfg, spec in ENERGY_CONFIGS.items():
        run = runs[FAMILY_OF[cfg]]
        vals = [energy_r2(run, c, spec) for c in languages]
        vals = [v for v in vals if v[0] is not None]
        if not vals:
            rows.append({"config": cfg, "family": FAMILY_OF[cfg], "share": macro_share.get(cfg), "energy": None, "r2": None, "share_per_energy": None, "n_languages": 0}); continue
        en, r2 = float(np.mean([v[0] for v in vals])), float(np.mean([v[1] for v in vals]))
        sh = macro_share.get(cfg)
        rows.append({"config": cfg, "family": FAMILY_OF[cfg], "share": sh, "energy": en, "r2": r2, "share_per_energy": None if sh is None or en <= 0 else sh / en, "n_languages": len(vals)})
    return rows


def flip_rows(geo, state, features=FLAGGED):
    """Per flagged feature and language: F+ (switched off) and F- (switched on) token counts, token counts and rates; plus the pooled row and the rank of the feature among all 16384 by pooled count."""
    fc = np.asarray(geo["flip_counts"]).astype(np.int64)
    lang = np.asarray(geo["lang"]).astype(np.int64)
    rows = []
    tot = fc.sum(0)  # [2, F]
    for f in features:
        rank = {k: int((tot[i] > tot[i, f]).sum()) + 1 for i, k in ((0, "f_plus"), (1, "f_minus"))}
        for li, code in enumerate(list(geo["languages"]) + ["ALL"]):
            n = int((lang == li).sum()) if li < len(geo["languages"]) else int(len(lang))
            p, m = (int(fc[li, 0, f]), int(fc[li, 1, f])) if li < len(geo["languages"]) else (int(tot[0, f]), int(tot[1, f]))
            rows.append({"state": state, "feature": f, "language": code, "n_tokens": n, "f_plus_off": p, "f_minus_on": m, "f_plus_rate": p / n if n else None, "f_minus_rate": m / n if n else None,
                         "rank_f_plus_pooled": rank["f_plus"] if code == "ALL" else None, "rank_f_minus_pooled": rank["f_minus"] if code == "ALL" else None})
    return rows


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


def main(argv=None):
    import torch
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--job-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args(argv)
    job, out = Path(a.job_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fp = fa.Run.from_file(job / "restore_FP_none.pt")
    n = len(next(iter(fp.ids.values())))
    D = fa.draws(n, a.boot, 0)
    controls = json.loads((job / "controls_q1.json").read_text())
    bounds = fa.Run.from_file(job / "restore_INT4_bounds.pt")
    runs = {fam: (bounds if fam == "bounds" else fa.Run.from_file(job / f"restore_INT4_{fam}.pt")) for fam in ("bounds", "codes", "span", "random", "controls")}
    # B
    B = group_minus_nm64(runs["controls"], fp, controls, FLAGGED, D)
    rep = draw_report(controls, FLAGGED, "nm64")
    gf = group_flagged(controls, FLAGGED)
    rf = draw_report(controls, FLAGGED, "rand64")
    _csv(out / "b_draws_excluded.csv", [{"language": c, "nm64_draws_excluded": rep[c]["n_excluded"], "nm64_clean_draws": ";".join(map(str, rep[c]["clean"])), "nm64_flagged_per_draw": " | ".join(",".join(map(str, f)) or "-" for f in rep[c]["flagged"]),
                                         "rand64_draws_excluded": rf[c]["n_excluded"], "group_flagged": ";".join(map(str, gf[c]))} for c in rep])
    _csv(out / "b_per_language.csv", [{"language": c, **{k: v for k, v in d.items() if k != "flagged_per_draw"}} for c, d in B["per_language"].items()])
    _csv(out / "b_contrast.csv", [{"variant": k, "n_languages": len(v["languages"]), "group_share": v["group"]["share"], "nm64_share": v["nm64"]["share"], "contrast": v["point"], "lo": v["lo"], "hi": v["hi"], "p": v["p"],
                                   "dropped_languages": ";".join(v["dropped_languages"])} for k, v in B.items() if k != "per_language"])
    # A: macro shares of the pre-registered tables (recomputed on the same draws), energy, R^2
    shares = {}
    for cfg, spec in ENERGY_CONFIGS.items():
        t = gs.share_table(runs[FAMILY_OF[cfg]], fp, spec, D=D)
        shares[cfg] = t["macro"]["point"] if t["macro"] else None
    langs = [c for c in bounds.languages if c in controls["languages"]]
    E_all = energy_table(runs, fp, shares, list(bounds.languages))
    _csv(out / "a_energy_vs_share_27lang.csv", [r for r in E_all if r["family"] != "controls"])
    E_ctl = energy_table(runs, fp, {k: shares[k] for k in ("group", "nm64", "act", "rand64")}, langs)
    _csv(out / "a_energy_vs_share_controls.csv", [r for r in E_ctl if r["family"] == "controls"])
    kept = [c for c in langs if rep[c]["clean"]]
    # flip counts of the flagged features (INT4, INT6 and their matched-norm isotropic controls)
    fl = []
    for st in ("INT4", "INT6", "ISO4", "ISO6"):
        p = job / f"geometry_{st}.pt"
        if p.exists():
            fl += flip_rows(torch.load(p, weights_only=False, map_location="cpu"), st)
    _csv(out / "a_flip_counts_flagged.csv", fl)
    (out / "sensitivity_summary.json").write_text(json.dumps({"B": B, "flagged": list(FLAGGED), "n_boot": a.boot, "seed": 0, "languages_kept_for_clean": kept}, indent=1, sort_keys=True, default=float) + "\n")
    (out / "provenance.json").write_text(json.dumps({"job_dir": str(job), "input_sha256": {p.name: _sha(p) for p in sorted(job.glob("restore_*.pt")) + [job / "controls_q1.json"] + sorted(job.glob("geometry_*.pt"))},
                                                       "code_sha256": {"q1_sensitivity.py": _sha(Path(__file__)), "gap_stats.py": _sha(Path(__file__).with_name("gap_stats.py"))}}, indent=1, sort_keys=True) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
