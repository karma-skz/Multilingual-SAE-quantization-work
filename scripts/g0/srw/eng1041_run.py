"""SRW J5 runner (spec section 9.3): English K64 ablation with and without feature 1041, full precision and GPTQ INT4. Entry point `srw.eng1041_run:main`, run through `run_gptq.sbatch ... wrap`.

It runs the frozen `phase1_func_run.main` (the code of the E4/E1 `gptq-func-eval` jobs: same gates, batches, NLL readout, item files and time guard) and only replaces its configuration
list (`phase1_func_run.build_configs`, looked up through the module attribute at call time) with the J5 list from `j5_configs`. The other arguments pass through unchanged, `--preset none` is
added (no frozen family is built). After the run: `meta_eng1041.json` (configuration list, output sha256s, the 9.3 analysis when both states exist) and a wandb run (offline by default)."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import phase1_func_run as fr  # noqa: E402
from srw import eng1041_analysis as an  # noqa: E402

LABEL = "K64"
WANDB_PROJECT = "anlp-project"


def j5_configs(man, run_langs, target=an.TARGET, feature=an.FEATURE, label=LABEL):
    """The J5 configurations (names as `eng1041_analysis.names`): the original group and every manifest control draw, the group without the feature, the group with the feature replaced by
    the next-ranked one (same size), on the target's text; the feature alone on every language of the run."""
    if target not in run_langs:
        raise ValueError(f"{target} is not in the run")
    i = run_langs.index(target)
    ranked = list(man["groups"][target]["all"]); k = man["sizes"][target][label]
    group = ranked[:k]
    if feature not in group:
        raise ValueError(f"feature {feature} is not in the {label} group of {target}")
    minus = [f for f in group if f != feature]
    repl = [f for f in ranked[:k + 1] if f != feature]
    assert len(minus) == k - 1 and len(repl) == k
    t = lambda ids: torch.tensor(ids, dtype=torch.long)
    nm = an.names(target, feature, n_ctrl=len(man["controls"][target][label]))
    cfgs = [{"name": nm["group"], "kind": "ablate", "idx": t(group), "langs": {i}}]
    cfgs += [{"name": n, "kind": "ablate", "idx": t(d), "langs": {i}} for n, d in zip(nm["ctrls"], man["controls"][target][label])]
    cfgs += [{"name": nm["minus"], "kind": "ablate", "idx": t(minus), "langs": {i}},
             {"name": nm["repl"], "kind": "ablate", "idx": t(repl), "langs": {i}},
             {"name": nm["single"], "kind": "ablate", "idx": t([feature]), "langs": set(range(len(run_langs)))}]
    return cfgs


def make_builder(target, feature, record):
    def build(man, run_langs, targets, panel, families, off_target_label="K64", **kw):
        cfgs = j5_configs(man, run_langs, target, feature)
        record[:] = [{"name": c["name"], "n_features": int(c["idx"].numel()), "features": c["idx"].tolist() if c["idx"].numel() <= 64 else None,
                      "languages": sorted(run_langs[j] for j in c["langs"])} for c in cfgs]
        return cfgs
    return build


def _opt(argv, flag, default=None):
    return argv[argv.index(flag) + 1] if flag in argv and argv.index(flag) + 1 < len(argv) else default


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def summarize(out, split, target, feature, configs, n_boot=10000):
    """meta_eng1041.json: configurations, sha256 of every item file, and the 9.3 analysis when the FP and INT4 files both exist."""
    out = Path(out)
    files = {p.name: _sha(p) for p in sorted(out.glob(f"func_lm_{split}_*.pt"))}
    meta = {"spec": "docs/superpowers/plans/2026-12-08-q1-q2-q3-experiment-specs.md section 9.3", "target": target, "feature": feature, "configs": configs, "item_files_sha256": files}
    fp, q = out / f"func_lm_{split}_FP.pt", out / f"func_lm_{split}_INT4.pt"
    if fp.exists() and q.exists():
        a, b = torch.load(fp, weights_only=False), torch.load(q, weights_only=False)
        meta["analysis"] = an.analyse(a["items"], b["items"], list(a["languages"]), target, feature, n_boot=n_boot)
    (out / "meta_eng1041.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    return meta


def headline(meta):
    a = meta.get("analysis")
    if not a:
        return {}
    v = a["variants"]
    h = {"gate_repro_passed": a["gate_repro"]["passed"], "verdict": a["primary"]["verdict"]}
    for cs in an.CONTROL_SETS:
        for var in ("group", "minus", "repl"):
            h[f"{cs}/{var}/dE"] = v[cs][var]["dE"]["point"]
        for var in ("minus", "repl"):
            h[f"{cs}/{var}/delta"] = v[cs][var]["delta"]["point"]
    return h


def main(argv=None, run=None, wandb_start=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--feature", type=int, default=an.FEATURE); ap.add_argument("--target", default=an.TARGET)
    ap.add_argument("--no-wandb", action="store_true"); ap.add_argument("--n-boot", type=int, default=10000)
    own, rest = ap.parse_known_args(argv)
    if "--preset" in rest or "--rescue" in rest:
        raise SystemExit("J5 builds its own configurations: do not pass --preset or --rescue")
    if "--precisions" not in rest or _opt(rest, "--out") is None:
        raise SystemExit("name the states with --precisions and the output with --out")
    out, split = _opt(rest, "--out"), _opt(rest, "--split", "pilot")
    os.environ.setdefault("WANDB_MODE", "offline")
    record = []
    fr.build_configs = make_builder(own.target, own.feature, record)
    lg = None
    if not own.no_wandb:
        start = wandb_start
        if start is None:
            import g0_wandb
            start = lambda **kw: g0_wandb.G0Logger.start(project=WANDB_PROJECT, tags=("srw", "j5", "eng1041"), **kw)
        Path(out).mkdir(parents=True, exist_ok=True)
        lg = start(name=f"srw-eng1041-{os.environ.get('SLURM_JOB_ID', 'local')}", out_dir=out,
                   config={"argv": argv, "commit": _opt(rest, "--commit", "unknown"), "target": own.target, "feature": own.feature, "spec": "9.3", "job": os.environ.get("SLURM_JOB_ID")})
    t0 = time.time()
    (run or fr.main)(rest + ["--preset", "none"])
    meta = summarize(out, split, own.target, own.feature, record, n_boot=own.n_boot)
    meta["seconds"] = time.time() - t0
    (Path(out) / "meta_eng1041.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    if lg is not None and getattr(lg, "active", False):
        try:
            lg.log({"seconds": meta["seconds"]})
            lg.run.summary.update({**headline(meta), "item_files_sha256": meta["item_files_sha256"]})
            (Path(out) / "wandb_run_id.txt").write_text(str(lg.run.id) + "\n")
            lg.run.finish()
        except Exception as e:  # noqa: BLE001
            print(f"[eng1041_run] wandb failed: {e}", file=sys.stderr)
    print("[eng1041_run]", json.dumps(headline(meta), default=str), flush=True)
    return meta


if __name__ == "__main__":
    main()
