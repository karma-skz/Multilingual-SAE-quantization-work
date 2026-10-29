"""Writes `reports/functional_validation/gemma9b/amendment_A2_gptq_recovery.json`, the dated amendment A2 of the Gemma-2-9B freeze: the GPTQ-only recovery run (tier 1, Study G) that fits the user's remaining Jarvis budget
(about 3 GPU-hours, 2026-10-29). Written BEFORE any 9B GPTQ number exists. It records the verbatim text of the pre-specified statistics R0 to R3 (the docstring block of `phase1_gemma9b_gptq_report.py`), the run (arm, states,
budget, profile), the inputs that are REUSED from the completed legacy-RTN run (sha256 of its Study G state files, of the feature-group manifest and of the selectivity file the manifest was built from), and the sha256 of the
report module, of `freeze.json` and of amendment A1. The amendments A1 and the freeze stay as they are; a later change is a new dated amendment, never a rewrite (the command refuses to overwrite).

    python make_gemma9b_recovery_amendment.py --base-commit <sha> --legacy-analysis <analysis.json of the completed run> --provenance <import_provenance.json>      write the amendment
    python make_gemma9b_recovery_amendment.py --verify                                                                                                          check this checkout against it (exit 0 = identical)
    python make_gemma9b_recovery_amendment.py --verify-inputs <dir with the legacy files>                                                                       also check the reused input files in <dir>"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import make_gemma9b_freeze as mf

ROOT = Path(__file__).resolve().parents[2]
REPORT = "scripts/g0/phase1_gemma9b_gptq_report.py"
FREEZE = ROOT / "reports/functional_validation/gemma9b/freeze.json"
A1 = ROOT / "reports/functional_validation/gemma9b/amendment_A1_three_arm.json"
OUT = ROOT / "reports/functional_validation/gemma9b/amendment_A2_gptq_recovery.json"
CODE = (REPORT,)
START, END = "Pre-specified statistics", "GPTQ-only reading (NOT the A1 verdict)"
RUN = {"arm": "gptq", "stage": "g (tier 1, Study G)", "states": ["INT4", "INT6 only if the budget guard allows it after INT4"], "profile": "gptq-recovery", "budget_hours": 3.0,
       "reused": "the completed legacy-RTN run: its FP and INT states, its feature groups (manifest) and its selectivity file are NOT recomputed; the GPTQ units use the legacy manifest",
       "not_run": ["rtn-matched arm", "tier 2 (Phase 1 survival and loss) for every arm", "legacy INT7, INT5, INT8 re-runs"]}
RULES = ["no frozen file is edited; the freeze of 2026-10-26 and amendment A1 are unchanged (their sha256 are recorded here)", "the 2B ratios are not recalibrated", "the statistics and thresholds are fixed before any 9B GPTQ number exists (this file is the proof)",
         "the A1 verdict is NOT given: the matched-RTN arm and tier 2 are missing and stay marked missing", "every difference is reported with its uncertainty; a rule that fails is a result",
         "a deviation (for example a smaller batch size) is a new dated amendment that says why; no post hoc language selection and no new thresholds after seeing numbers"]

sha = mf.sha


def extract_text(report_path):
    """The docstring block from the line starting `Pre-specified statistics` to the line starting `GPTQ-only reading (NOT the A1 verdict)` (inclusive), verbatim, with a final newline."""
    lines = Path(report_path).read_text(encoding="utf-8").splitlines()
    starts = [i for i, l in enumerate(lines) if l.startswith(START)]
    ends = [i for i, l in enumerate(lines) if l.startswith(END)]
    if not starts or not ends or ends[0] < starts[0]:
        raise ValueError(f"the report module has no block from a line starting {START!r} to a line starting {END!r}")
    return "\n".join(lines[starts[0]:ends[0] + 1]) + "\n"


def legacy_inputs(analysis_json, provenance_json):
    """-> {"state_files": {state: {file, sha256}}, "manifest_sha256", "selectivity_sha256"} from the completed run's `analysis.json` (meta.runs) and `import_provenance.json`."""
    an = json.loads(Path(analysis_json).read_text())
    runs = {s: {"file": r["file"], "sha256": r["sha256"]} for s, r in an["meta"]["runs"].items()}
    prov = json.loads(Path(provenance_json).read_text())
    files = {e["path"]: e["sha256"] for e in prov["artifact_files"]["files"]}
    man = json.loads(Path(provenance_json).parent.joinpath("results/manifest.json").read_text()) if Path(provenance_json).parent.joinpath("results/manifest.json").exists() else None
    return {"state_files": runs, "manifest_sha256": files["manifest.json"], "selectivity_sha256": (man["source"]["sha256"] if man else None),
            "artifact_revision": prov["artifact_files"].get("revision"), "artifact_repo": prov["artifact_files"].get("repo"), "artifact_prefix": prov["artifact_files"].get("prefix")}


def build(date, base_commit, inputs, root=ROOT, code=CODE, freeze_path=FREEZE, a1_path=A1):
    text = extract_text(Path(root) / REPORT)
    return {"kind": "gemma9b_amendment", "id": "A2", "decision": "D-089, amendment A2 (GPTQ-only recovery run; the decision number is assigned by main's cron)", "created": date, "base_commit": base_commit,
            "text": text, "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "run": RUN, "inputs_reused": inputs, "code_sha256": {rel: sha(Path(root) / rel) for rel in code},
            "freeze_sha256": sha(freeze_path), "amendment_A1_sha256": sha(a1_path), "rules": RULES}


def verify(path, root=ROOT, freeze_path=FREEZE, a1_path=A1, inputs_dir=None):
    """-> the mismatching items of an existing amendment ([] = identical): `text_sha256`, `report_text` (the module's block differs from the stored text), `code:<file>`, `freeze.json`, `amendment_A1`, and with `inputs_dir`
    `input:<name>` for a reused legacy file that is missing or differs."""
    a = json.loads(Path(path).read_text(encoding="utf-8"))
    bad = []
    if hashlib.sha256(a["text"].encode("utf-8")).hexdigest() != a["text_sha256"]:
        bad.append("text_sha256")
    if extract_text(Path(root) / REPORT) != a["text"]:
        bad.append("report_text")
    bad += [f"code:{rel}" for rel, h in a["code_sha256"].items() if sha(Path(root) / rel) != h]
    if sha(freeze_path) != a["freeze_sha256"]:
        bad.append("freeze.json")
    if sha(a1_path) != a["amendment_A1_sha256"]:
        bad.append("amendment_A1")
    if inputs_dir is not None:
        d = Path(inputs_dir)
        for state, r in a["inputs_reused"]["state_files"].items():
            f = d / r["file"]
            if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != r["sha256"]:
                bad.append(f"input:{r['file']}")
        for name, key in (("manifest.json", "manifest_sha256"),):
            f = d / name
            if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != a["inputs_reused"][key]:
                bad.append(f"input:{name}")
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-commit", default=""); ap.add_argument("--legacy-analysis"); ap.add_argument("--provenance"); ap.add_argument("--out", default=str(OUT)); ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--freeze", default=str(FREEZE)); ap.add_argument("--a1", default=str(A1)); ap.add_argument("--verify", action="store_true"); ap.add_argument("--verify-inputs")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.verify or a.verify_inputs:
        bad = verify(out, root=a.root, freeze_path=a.freeze, a1_path=a.a1, inputs_dir=a.verify_inputs)
        if bad:
            raise SystemExit(f"this checkout differs from amendment A2: {bad}")
        print("amendment A2 verified: text, report module, the 9B freeze and amendment A1 are the frozen ones" + ("; the reused legacy inputs match" if a.verify_inputs else ""))
        return 0
    if not (a.base_commit and a.legacy_analysis and a.provenance):
        ap.error("--base-commit, --legacy-analysis and --provenance are required unless --verify")
    if out.exists():
        raise SystemExit(f"{out} exists: an amendment is never rewritten (write a new dated amendment)")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(build(time.strftime("%Y-%m-%d %H:%M"), a.base_commit, legacy_inputs(a.legacy_analysis, a.provenance), a.root, CODE, a.freeze, a.a1), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
