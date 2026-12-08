# HANDOVER: continuing the SRW project with only this git repo and the Ada account

A new agent needs: (1) this repo, (2) SSH access `karma@ada-gw1` (key auth; VPN must be up), (3) the HF/wandb tokens that already live on Ada (never print them). Nothing else is required. Start with `instructions.md` (hard rules, procedures), then `progress.md` (newest entries and any HOLD override everything).

**Concurrency: only one agent at a time. Follow the session-lock protocol in `instructions.md` section 0b (LOCK file on branch `srw-work`; acquire and push before working, release when done; leave a `NEXT:` line in `progress.md`).**

## Directory map
- `instructions.md`: entry point: hard rules, reading order, Ada access, logging/archiving policy, VPN procedure, model routing.
- `progress.md`: dated log of everything done, job ids, sha256 hashes, decisions. Append, never rewrite. (Also linked from `docs/superpowers/plans/progress-log.md`.)
- `docs/superpowers/plans/`:
  - `2026-12-07-central-question-and-experiments.md`: current plan, claim status, Q1/Q2/Q3, job queue.
  - `2026-12-08-q1-q2-q3-experiment-specs.md`: exact pre-registered specs, decision rules, confounds; section 9 = sensitivity analyses declared after Q2.
  - `2026-12-05-srw-paper-strengthening.md`: earlier plan (paper build tasks, constraints).
- `scripts/g0/srw/`: all SRW code: `common.py`, `restore_engine.py`, `gap_stats.py`, `q1_*`, `q2_*` (incl. `q2_english.py`), `q3_*`, `e1_amplification.py`, `symmetric.py`; `prereg/` = frozen Q3 prompts/sets (sha256 in progress.md; never edit).
- `scripts/g0/tests/test_srw_*.py` (+`srw_toy.py`): tests (TDD; run `cd scripts/g0 && ../../.venv/bin/python -m pytest tests/test_srw_*.py`; CPU torch venv: `uv venv .venv`).
- `scripts/g0/` (rest) and `scripts/g0/run_gptq.sbatch`: original pipeline, pinned/frozen: import, do not edit.
- `out/srw/`: analysis outputs with verdict-first `report.md` + CSV/JSON: `q2_lowrank/` (closed null; `opus_analysis.md` is authoritative for wording), `q2_english/`, `q1_fvu/`, `e1_amplification/`, `symmetric_table.csv`; `job_meta/<job>/` = small metadata (gates.json, meta, stages, provenance) copied from each Ada job. Large `.pt` outputs are on Ada and on the HF dataset repo (hashes in progress.md).
- `paper/srw/`: `shared/numbers.tex` (every number is a macro with a source comment; never overwrite wholesale), `shared/references.bib`, `naacl-long/main.tex` (main target, deadline 11 Jan 2027), `eacl-short/main.tex` (only if realistic; 15 Dec 2026; 4-page content limit), `build.sh`, `check_anon.sh <pdf>` (must pass), `check_pending.sh` (lists unresolved `\pending` numbers).
- `reports/`: project ground truth and reviews: `PROJECT_RESULTS.md`, `COMPLETE_FINDINGS.md`, `decisions_and_anomalies.md`, `srw_code_review_*`, `srw_smoke_*`, `srw_new_experiment_proposals.md`, lit review + novelty audit (`SAE quantization paper ...md`), `gptq_extension/`.
- `research_notes/`: background notes. `README.md`: older course deliverables.

## State at handover (2026-12-08; verify in progress.md)
- Q2 (language low-rank repair): CLOSED, null; in both papers (main text). Done.
- Q1 job 120402 (stage C_random at last check; ~12 h limit) and Q3 job 120404 (generation; 8 h limit) were running on Ada. Outputs go to `/home2/karma/duan-verify/out/phase1/<job>`; when COMPLETED: fetch with scp into a folder outside the repo, verify sha256, copy small metadata to `out/srw/job_meta/<job>/`, run `scripts/g0/srw/run_q1_analysis.py` / `python -m srw.q3_run --stages lid analysis`, write `out/srw/<q>/report.md`, add macros, update papers, log hashes in progress.md.
- Pre-declared extras before opening Q1/Q3 results: spec section 9.
- Open: Q3 needs verified GlotLID labels (`prereg/q3_glotlid_labels.json` has `verified:false`; fastText needs numpy<2); `wandb sync` the offline runs from Ada's login node; upload outputs to the HF dataset repo with `scripts/g0/hf_artifacts.py`; optional Ada job J4 (English with/without feature 1041) specced in `out/srw/q2_english/report.md` (needs `--extra-spans` code); EACL go/no-go ~12 Dec.
- Manual items only the user can do: first-author/OpenReview, Neurocomputing PII check, contact Duan, verify `VERIFY` bib entries, confirm central question.

## Working on Ada with only SSH
```
ssh -n -o BatchMode=yes karma@ada-gw1 'export PATH=$PATH:/opt/slurm/bin; squeue -u karma; sacct -j <id> -X -o JobID,State,Elapsed'
```
- Workdir `/home2/karma/duan-verify` (env, hf_cache with gemma-2-2b + SAE, `phase1/data`, `gptq/calibration`, `logs/gptq-<job>.out`, `out/phase1/<job>`, plain-copy snapshots `phase1/repo_srw_*`). Never delete there without the user's OK; do not touch `~/semeval27-reteco-1b`.
- To deploy new code: copy the repo scripts into a NEW snapshot dir (never edit a running job's snapshot), then submit via `$SNAP/scripts/g0/run_gptq.sbatch <name> wrap --entry srw.q1_run:main --weights gptq -- ...` with `-A nlp --exclude=gnode066,gnode068,gnode069,gnode076`, env `FROZEN=1,RECORD=1,WANDB_MODE=offline,G0_WANDB=1`; at most two of our GPU jobs at once. Exact command patterns are in the job sections of the specs and in progress.md (grep the job ids).
- If Ada does not resolve: VPN dropped; see the VPN section of `instructions.md` (needs the user's local `~/run_vpn.sh`; without it, ask the user to reconnect).
- Handing over by git only: commit and push the branch, the next agent clones and reads this file. Anything not in git or on Ada/HF does not exist for them: commit small results, put big ones on HF with hashes in progress.md.
