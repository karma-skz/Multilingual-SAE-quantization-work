"""Log the Q3 lid+analysis stage to wandb (offline unless WANDB_MODE says otherwise): config = snapshot / job / hashes, summary = decision.json (flattened scalars + json) and sha256 of the outputs. Never prints tokens."""
import argparse, hashlib, json, os
from pathlib import Path
import wandb

ap = argparse.ArgumentParser()
ap.add_argument("--job", required=True)
ap.add_argument("--analysis", required=True)
ap.add_argument("--snapshot", required=True)
ap.add_argument("--name", default="srw-q3-lid-analysis-20261208")
a = ap.parse_args()
os.environ.setdefault("WANDB_MODE", "offline")
job, an = Path(a.job), Path(a.analysis)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
outs = {str(p.relative_to(job if job in p.parents else an)): sha(p) for d in (job, an) for p in sorted(d.glob("*")) if p.is_file() and p.suffix in (".json", ".csv", ".jsonl", ".md") and p.name != "wandb_run_id.txt"}
meta = json.loads((job / "meta_lid.json").read_text()) if (job / "meta_lid.json").exists() else {}
cfg = {"experiment": "srw-q3-lid-analysis", "stack": "GlotLID v3 + gemma-2-2b tokenizer", "snapshot": a.snapshot, "job_dir": str(job), "generation_slurm_job": 120404, "generation_wandb_run": (job / "wandb_run_id.txt").read_text().strip(),
       "glotlid_model_sha256": meta.get("glotlid_model_sha256"), "spec_sha256": meta.get("spec_sha256"), "prereg_sha256": meta.get("prereg_sha256"), "label_overrides": meta.get("label_overrides")}
run = wandb.init(project="anlp-project", name=a.name, config=cfg, tags=["srw", "q3", "lid-analysis"], dir=str(job))
dec = json.loads((an / "decision.json").read_text()) if (an / "decision.json").exists() else {}
run.summary.update({"decision_json": json.dumps(dec)[:20000], **{f"sha256/{k}": v for k, v in outs.items()}})
(job / "wandb_lid_run_id.txt").write_text(run.id + "\n")
run.finish()
print("wandb run", run.id)
