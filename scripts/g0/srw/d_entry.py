"""Experiment D (spec section 9.4): entry wrapper around the frozen `phase1_func_run.main`, which is called with its own arguments unchanged. It adds what the frozen entry point does not record: the
state label (`--d-state`, consumed here), a check that the label matches the weights actually applied (a NOISE4 state must leave noise_manifest.json, a GPTQ state must not), `meta_d.json` (item-file
sha256s, pool and artifact hashes, the noise report) and a wandb run (offline by default, synced later from the login node).

  run_gptq_alt.sbatch <name> -- ... with WRAPPER="... --entry srw.d_entry:main ..." and entry arguments starting with --d-state GPTQ-s2 (or GPTQ-s3, NOISE4-n0, NOISE4-n1)"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

WANDB_PROJECT = "anlp-project"
STATE_RE = re.compile(r"^(GPTQ-(v1|s2|s3)|NOISE4-n\d+)$")
V1_POOL_SHA256 = "543234593913c4434b42bac71de8231618afbd5a035f248c1e13d284f73dd816"   # reports/gptq_extension/calibration_freeze.json pool_sha256 (the frozen v1 pool)
NOISE_KEYS = ("seed", "ratio_min", "ratio_max", "noise_artifact_sha256", "gptq_v1_sha256")


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _json(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main(argv=None, run=None, wandb_start=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(add_help=False); ap.add_argument("--d-state", required=True)
    own, rest = ap.parse_known_args(argv)
    if not STATE_RE.match(own.d_state):
        raise SystemExit(f"unknown D state {own.d_state!r}")
    p = argparse.ArgumentParser(add_help=False); p.add_argument("--out"); p.add_argument("--commit", default="unknown")
    ent = p.parse_known_args(rest)[0]
    if ent.out is None:
        raise SystemExit("the entry point needs --out")
    out = Path(ent.out); out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("WANDB_MODE", "offline")
    lg = None
    if wandb_start is None:
        import g0_wandb
        wandb_start = lambda **kw: g0_wandb.G0Logger.start(project=WANDB_PROJECT, tags=("srw", "d", own.d_state), **kw)
    lg = wandb_start(name=f"srw-d-{own.d_state}-{os.environ.get('SLURM_JOB_ID', 'local')}", out_dir=str(out),
                     config={"argv": argv, "state": own.d_state, "commit": ent.commit, "spec": "9.4", "job": os.environ.get("SLURM_JOB_ID")})
    t0 = time.time()
    if run is None:
        import phase1_func_run
        run = phase1_func_run.main
    run(rest)
    noise = _json(out / "noise_manifest.json")
    is_noise = own.d_state.startswith("NOISE4-")
    if is_noise and noise is None:
        raise SystemExit(f"{own.d_state}: no noise_manifest.json in {out}: the weights applied were not the noise state")
    if not is_noise and noise is not None:
        raise SystemExit(f"{own.d_state}: {out} holds noise_manifest.json: the weights applied were the noise state")
    w = _json(out / "weights_manifest.json") or {}
    pool = w.get("pool_sha256")
    if own.d_state.startswith("GPTQ-s") and pool == V1_POOL_SHA256:
        raise SystemExit(f"{own.d_state}: the artifact was built from the v1 calibration pool (check CAL_FREEZE / CAL_TEXT / GPTQ_FREEZE)")
    if (own.d_state == "GPTQ-v1" or is_noise) and pool != V1_POOL_SHA256:
        raise SystemExit(f"{own.d_state}: expected the v1 calibration pool, got {pool}")
    if is_noise and noise.get("seed") != int(own.d_state.split("-n")[1]):
        raise SystemExit(f"{own.d_state}: the noise manifest has seed {noise.get('seed')}")
    meta = {"state": own.d_state, "spec": "9.4", "commit": ent.commit, "job": os.environ.get("SLURM_JOB_ID"), "argv": argv, "seconds": time.time() - t0,
            "item_files_sha256": {f.name: _sha(f) for f in sorted(out.glob("func_lm_*.pt"))},
            "weights": {k: w.get(k) for k in ("method", "pool_sha256", "calibration_freeze_sha256", "gptq_freeze_sha256", "artifact_sha256")},
            "noise": {k: noise.get(k) for k in NOISE_KEYS} if noise is not None else None}
    (out / "meta_d.json").write_text(json.dumps(meta, indent=1, default=str) + "\n", encoding="utf-8")
    if lg is not None and getattr(lg, "active", False):
        try:
            lg.log({"seconds": meta["seconds"]})
            summ = {"state": own.d_state, "item_files_sha256": meta["item_files_sha256"], "pool_sha256": meta["weights"]["pool_sha256"], "artifact_sha256": meta["weights"]["artifact_sha256"]}
            if noise is not None:
                summ.update({f"noise_{k}": noise.get(k) for k in NOISE_KEYS})
            lg.run.summary.update(summ)
            (out / "wandb_run_id.txt").write_text(str(lg.run.id) + "\n")
            lg.run.finish()
        except Exception as e:  # noqa: BLE001
            print(f"[d_entry] wandb failed: {e}", file=sys.stderr)
    print("[d_entry]", json.dumps({"state": own.d_state, "items": meta["item_files_sha256"], "noise": meta["noise"]}, default=str), flush=True)
    return meta


if __name__ == "__main__":
    main()
