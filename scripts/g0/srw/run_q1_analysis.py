"""SRW WP5 Q1: run the analysis on a fetched J1 job directory and write tables (CSV/JSON) only; no verdict prose, no report.md.

  python scripts/g0/srw/run_q1_analysis.py --job-dir <transfer_runs/srw-q1-<jobid>> --out out/srw/q1_geometry    --part geometry
  python scripts/g0/srw/run_q1_analysis.py --job-dir <...>                          --out out/srw/q1_restoration --part restoration
  python scripts/g0/srw/run_q1_analysis.py --job-dir <...>                          --out out/srw/q1_fvu         --part within
  python scripts/g0/srw/run_q1_analysis.py --job-dir <...> --out out/srw/q1_decision --part decide --geometry-out out/srw/q1_geometry --restoration-out out/srw/q1_restoration

The job is refused unless `meta_q1.json` says complete and no aborting gate failed (`--allow-incomplete` overrides the first, for smoke runs). Every output directory gets `provenance.json` (sha256 of the inputs
read, of the code, and the frozen rule hash). Registration of the results in wandb / the HF archive is a separate step (instructions.md, logging policy)."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srw import q1_analysis as an  # noqa: E402

HERE = Path(__file__).resolve().parent
CODE = ("q1_analysis.py", "run_q1_analysis.py", "gap_stats.py", "q1_geometry.py", "q1_fvu.py", "e1_amplification.py")
PARTS = {"geometry": ("geometry_*.pt", "gates.json", "meta_q1.json"),
         "restoration": ("restore_*.pt", "gates.json", "meta_q1.json", "controls_q1.json", "controls_q1_policy.json"),
         "within": ("fidelity_sent_FP.pt", "restore_INT4_bounds.pt", "gates.json", "meta_q1.json")}


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_csv(path, rows, fields=None):
    rows = list(rows)
    fields = fields or (list(rows[0]) if rows else [])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, sort_keys=True, default=float) + "\n")


def check_job(job, allow_incomplete=False):
    """Refuse an incomplete job and a job with a failed aborting gate. -> gates dict (possibly empty)."""
    job = Path(job)
    meta = json.loads((job / "meta_q1.json").read_text()) if (job / "meta_q1.json").exists() else {}
    if not meta.get("complete") and not allow_incomplete:
        raise SystemExit(f"{job}: meta_q1.json is missing or not complete (use --allow-incomplete for a smoke run)")
    gates = json.loads((job / "gates.json").read_text()) if (job / "gates.json").exists() else {}
    bad = [k for k, v in gates.items() if v.get("ok") is False and v.get("abort", True)]
    if bad:
        raise SystemExit(f"{job}: aborting gate(s) failed: {bad}")
    return gates, meta


def provenance(job, out, part, extra=None):
    inputs = {}
    for pat in PARTS.get(part, ()):
        for p in sorted(Path(job).glob(pat)):
            inputs[p.name] = _sha(p)
    prov = {"part": part, "job_dir": str(job), "input_sha256": inputs, "code_sha256": {c: _sha(HERE / c) for c in CODE}, "rules_sha256": an.rules_sha256(), "rules": an.dataclasses.asdict(an.RULES), **(extra or {})}
    write_json(Path(out) / "provenance.json", prov)


def run_geometry(job, out, boot, **kw):
    r = an.analyse_geometry(job, n_boot=boot)
    macro_rows = [{"state": s, "stat": st, **{k: v for k, v in m.items()}} for (s, st), m in r["macro"].items()]
    write_csv(out / "geometry_macro.csv", macro_rows, ["state", "stat", "macro", "lo", "hi", "n_tokens", "n_excluded"])
    write_csv(out / "geometry_by_language.csv", r["by_language"], ["state", "stat", "language", "value", "n_tokens", "n_excluded"])
    write_csv(out / "geometry_by_dx_decile.csv", r["by_decile"], ["state", "stat", "bin", "n", "ref_lo", "ref_hi", "median"])
    write_csv(out / "geometry_by_common_bins.csv", r["by_common_bins"], ["state", "stat", "bin", "n", "ref_lo", "ref_hi", "median"])
    write_csv(out / "flips_by_language.csv", r["flips"])
    write_csv(out / "iso_vs_int.csv", [{"state": s, "iso_state": an.ISO_OF[s], **v} for s, v in list(r["iso"].items()) + list(r["iso_pool"].items())], ["state", "iso_state", "stat", "point", "lo", "hi", "B", "seed"])
    write_json(out / "sign_convention.json", r["sign"])
    write_json(out / "summary.json", r["summary"])
    provenance(job, out, "geometry", {"n_boot": boot})


def run_restoration(job, out, boot, gates=None, **kw):
    r = an.analyse_restoration(job, n_boot=boot)
    write_csv(out / "restoration_by_language.csv", r["by_language"], ["precision", "language", "config", "gap", "gap_lo", "gap_hi", "rec", "rec_lo", "rec_hi", "share", "share_lo", "share_hi", "energy_captured"])
    write_csv(out / "restoration_macro.csv", list(r["macro"].values()), ["precision", "config", "n_languages", "n_defined", "share", "share_lo", "share_hi", "cl_lo", "cl_hi", "rec", "rec_lo", "rec_hi"])
    write_csv(out / "contrasts.csv", [{"contrast": k, "family": "H-Q1", **v} for k, v in r["contrasts"].items()], ["contrast", "family", "point", "lo", "hi", "p", "p_holm", "reject", "evaluable"])
    write_csv(out / "interactions.csv", [{"interaction": k, **v} for k, v in r["interactions"].items()], ["interaction", "point", "lo", "hi", "p", "evaluable"])
    write_csv(out / "bridge_check.csv", r["bridge"], ["config", "target", "value", "diff", "tolerance", "ok", "n_languages"])
    write_csv(out / "nm64_energy.csv", r["nm64_energy"], ["language", "group", "act", "rand64", "nm64", "nm64_over_group", "rand64_over_group", "act_over_group", "norm_ratio_group", "norm_ratio_nm64", "norm_ratio_rand64"])
    write_csv(out / "none_check.csv", [{"file": k, **v} for k, v in r["none_check"].items()], ["file", "identical_to_bounds"])
    write_csv(out / "gates.csv", [{"gate": k, "ok": v.get("ok"), "abort": v.get("abort")} for k, v in (gates or {}).items()], ["gate", "ok", "abort"])
    write_json(out / "sign_convention.json", an.restoration_sign_checks(r))
    write_json(out / "summary.json", r["summary"])
    provenance(job, out, "restoration", {"n_boot": boot})


def run_within(job, out, boot, **kw):
    r = an.within_language(job, n_boot=boot)
    rows = [{"model": m, "predictor": p, **v} for m, d in r["models"].items() for p, v in d.items()]
    write_csv(out / "within_language.csv", rows, ["model", "predictor", "beta", "lo", "hi", "p"])
    c = r["collinearity"]
    write_csv(out / "within_language_collinearity.csv", [{"quantity": "corr_fvu_logN", "value": c["corr_fvu_logN"]}, {"quantity": "corr_fvu_absx", "value": c["corr_fvu_absx"]},
                                                         {"quantity": "corr_logN_absx", "value": c["corr_logN_absx"]}] + [{"quantity": f"vif_{v['predictor']}", "value": v["vif"]} for v in c["vif"]], ["quantity", "value"])
    write_json(out / "summary.json", {k: v for k, v in r.items()})
    provenance(job, out, "within", {"n_boot": boot})


def run_decide(job, out, geometry_out, restoration_out, **kw):
    g = json.loads((Path(geometry_out) / "summary.json").read_text())
    r = json.loads((Path(restoration_out) / "summary.json").read_text())
    dec = an.decide_q1(g, r)
    write_json(Path(out) / "decision.json", {**dec, "inputs": {"geometry_summary_sha256": _sha(Path(geometry_out) / "summary.json"), "restoration_summary_sha256": _sha(Path(restoration_out) / "summary.json")}})
    provenance(job, out, "decide", {"geometry_out": str(geometry_out), "restoration_out": str(restoration_out)})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--job-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", required=True, choices=("geometry", "restoration", "within", "decide"))
    ap.add_argument("--boot", type=int, default=an.RULES.n_boot, help="bootstrap draws (default: the frozen 2000; other values are for tests and smoke runs only)")
    ap.add_argument("--allow-incomplete", action="store_true")
    ap.add_argument("--geometry-out")
    ap.add_argument("--restoration-out")
    a = ap.parse_args(argv)
    gates, _ = check_job(a.job_dir, a.allow_incomplete)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.part == "decide":
        if not (a.geometry_out and a.restoration_out):
            raise SystemExit("--part decide needs --geometry-out and --restoration-out")
        run_decide(a.job_dir, out, a.geometry_out, a.restoration_out)
    else:
        {"geometry": run_geometry, "restoration": run_restoration, "within": run_within}[a.part](a.job_dir, out, a.boot, gates=gates)
    print("wrote", out)


if __name__ == "__main__":
    main()
