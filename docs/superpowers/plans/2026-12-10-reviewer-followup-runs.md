# Reviewer follow-up runs R-A to R-G (planning document; no code, no jobs)

Written 2026-12-10 (round 5 continuation). Status: PLAN ONLY. Nothing here runs before the EACL SRW submission (14 Dec). Every run needs the authors' predictions and priors (section "Pre-specification") committed BEFORE its job is submitted.

## Why these runs

Simulated reviewers of `paper/srw/eacl-long/main.tex` asked whether the headline restoration result (64 language features recover 2.0% of the 4-bit loss gap; whole layer-12 residual 41.4%; oracle 64-dim subspace 18.8%) depends on choices we made once: K = 64, GPTQ draw v1, energy-ranked oracle directions, layer 12, the dense features inside some groups, and eng/hin-only off-target texts. The round-5 audit (progress.md 2026-12-10) established what already exists:

| Concern | Exists | Missing |
|---|---|---|
| K other than 64 | removal K16/K64/all (`families.csv`) | restoration at any K but 64 |
| Calibration draw | removal on s2/s3 (`out/srw/d_seeds_noise/`) | restoration on s2/s3 |
| What the group leaves out | group, full, span/cospan, error | whole residual minus the group's code change |
| Loss vs energy subspace | energy oracle (`q2_fit.oracle_subspaces`, dev) | loss/gradient-ranked 64-dim subspace |
| Dense features in groups | clean-control sensitivity R5 (22 langs), eng 1041 test | density-screened groups (and controls) |
| Cross-language removal | off-target on eng/hin text only | 27 x 27 matrix |
| Layer | whole-residual restoration at 6/12/18 | feature restoration outside layer 12 |

## Shared facts and reuse (verify each before use)

- Model, SAE, splits, edits: as the paper's Setup; restoration code `scripts/g0/srw/q1_run.py` (stages E, C_*), controls `scripts/g0/srw/q1_controls.py` (`normmatched64`, random64), share arithmetic `scripts/g0/srw/gap_stats.py`; groups/controls `reports/functional_validation/groups_manifest.json` (Ks 16, 64, all; 5/5/3 activity-matched draws).
- GPTQ states: v1 (hash in `reports/gptq_extension/artifact_hashes.json`), s2 `cc43b27b3c07...` and s3 `ca4fa1175fa9...` (`reports/gptq_extension/artifact_hashes_s{2,3}.json`); env-selected entry `scripts/g0/srw_ada/run_gptq_alt.sbatch` (to verify it accepts a restoration entry point).
- Oracle subspaces: `scripts/g0/srw/q2_fit.py:320` (top eigenvectors of the uncentred dev damage moment), projection `scripts/g0/srw/q2_deltas.py:31`.
- Gradient code: `scripts/g0/transfer_followup/gradients.py`, `scripts/g0/phase1_transfer_gradient_check.py` (to verify they give d loss / d residual at layer 12 for Gemma-2-2B).
- Timing basis (job 120402, RTX 2080 Ti, `out/srw/job_meta/srw-q1-full-120402/meta_q1.json` stages_done): FP pass 7 min, restoration controls stage E 53 min (group + 3 nm64 + 3 act + 3 rand64 = 10 configs, 27 languages, i.e. about 5 min per config), C_bounds 30 min, C_layers 22 min, whole job 9.7 h. Removal on one GPTQ state: 0:56-1:26 (jobs 121979/121980).
- Ada rules (instructions.md section 3): at most two of our GPU jobs at once, plain-copy snapshot per job, wandb offline + HF archive with MANIFEST.sha256, frozen gates.

## Runs

### R-A Restoration K-sweep (K = 16 and K = all) on draw v1
- **Question / reviewer concern:** is the small restoration share an artefact of K = 64?
- **Design:** INT4 v1, layer 12, devtest 300 sentences x 27 languages. Configs: group K16, group K-all (73-1,719 features), each with 3 norm-matched controls of the SAME size drawn by `normmatched64` generalised to size K (dev statistic only), plus 3 random-K. K64 rows re-run as a bridge (must equal 120402 to the last digit).
- **New code:** size parameter in `q1_controls.normmatched64` (new function, pinned one untouched); config builder entries; tests `test_srw_ra_*.py`.
- **Outputs:** `out/srw/ra_ksweep/restoration_by_language.csv`, macro shares with language-cluster CIs; share vs restored energy R2 per K.
- **Decision rule (freeze before data):** group-minus-norm-matched excess at K-all; label "K64 understates" if the excess exceeds 3 points with cluster lo > 0, else "K-robust". Shares compared against the oracle of the same rank (`q2_fit` rank K) where it exists.
- **Cost:** about 8 configs x 5 min x (K-all larger edit, assume x2) = 1.5 GPU h; one job, 3 h limit.
- **Risk:** K-all controls for English (1,719 features) exceed the non-selective pool restricted to firing features; then cap at pool size and say so.
- **Paper text by outcome:** robust -> one sentence in App. "Implementation Details"; understates -> R1 row gains a K-all entry and the abstract's 2.0% gets a K caveat.

### R-B Restoration on calibration draws s2 and s3
- **Question / concern:** do 2.0% (group) and 41.4% (whole residual) replicate across GPTQ calibration draws? Strongest single addition.
- **Design:** INT4 s2 and s3, configs group K64, nm64 x3, full (whole residual), plus FP donor; same sentences and seeds as 120402.
- **Reuse:** `q1_run.py` stages E and C_bounds; `run_gptq_alt.sbatch` for the alternative artifacts (to verify), gates G-FP (FP rows equal 120402) and artifact-hash gates.
- **New code:** an entry wrapper selecting stages E + C_bounds only (no pinned edit).
- **Outputs:** `out/srw/rb_draws/` per draw; per-language Spearman of group share across draws.
- **Decision rule:** "replicates" if both draws' group share lies in [1.0, 3.3] (the v1 cluster CI) and full share in [38.4, 44.3]; otherwise report the spread as the result.
- **Cost:** per draw FP 7 + E 53 + bounds 30 min = 1.5 h; two jobs in parallel, about 2 h wall-clock.
- **Paper text:** replicates -> Limitations "one GPTQ artifact for most analyses" narrows to the remaining analyses; not -> R1/R3 report a range over draws.

### R-C Complement test
- **Question / concern:** if restoring the whole residual recovers 41.4% and the group 2.0%, how much does the whole residual lose WITHOUT the group's code change?
- **Design:** INT4 v1, config `full_minus_group`: x_q + (x_fp - x_q) - sum_{f in G} (a_fp,f - a_q,f) d_f, per language; controls: same with each nm64 draw.
- **New code:** one delta function next to `q2_deltas.projection_delta_fn`; test that full_minus_group + group = full on random tensors.
- **Decision rule:** "group necessary" if full minus full_minus_group exceeds group-minus-control by 2 points with lo > 0 (interaction); else "additive, group not special".
- **Cost:** 4 configs x 5 min, about 0.5 GPU h; can be bundled with R-A.
- **Paper text:** one row in Table 2 and one sentence in Section 5.

### R-D Loss-ranked 64-dim subspace
- **Question / concern:** the oracle 18.8% is energy-ranked; would loss-ranked directions do much better, changing "no set of 64 directions holds most of it"?
- **Design:** on DEV, accumulate the gradient of next-token loss w.r.t. the layer-12 residual in the INT4 model, form G = mean g g^T (or g dx^T, decide pre-data), take top-64 eigenvectors per language; evaluate restoration Q Q^T dx on devtest exactly like the energy oracle. Compare with energy oracle k64 (18.8%) and the language K64 span (8.0%).
- **Reuse:** gradient code (to verify), `q2_fit` accumulators, `q2_deltas.projection_delta_fn`.
- **Decision rule:** "loss ranking matters" if share exceeds the energy oracle by 5 points with cluster lo > 0.
- **Cost:** dev gradient pass about 1 GPU h + eval 0.5 h. Larger risk of memory issues on 11 GB GPUs (backward through 26 layers).
- **Paper text:** belongs to the next paper unless it changes the abstract sentence on 64 directions.

### R-E Density-screened K64 groups
- **Question / concern:** does the Yoruba/Sundanese restoration excess come from dense features inside the groups?
- **Design:** screen fixed before data: exclude any selective feature with dev firing rate >= 0.10 in >= 3 non-peak languages (audit: Yoruba has 20 such features in its K64, Sundanese 7); refill each group to 64 from the next selective features by dev mean activation; apply the same screen to the control pool; re-run removal E (FP, INT4) and restoration (group, nm64).
- **Reuse:** `phase1_func_groups` (new manifest written by a wrapper, pinned module untouched), `selectivity.pt` from HF (`runs/gptq-extension/stage1/gptq-p1-mask/eq/selectivity.pt`, verify sha256 in MANIFEST-part1).
- **Decision rule:** "excess survives screening" if group-minus-nm64 stays >= 0.5 points with lo > 0 and Yoruba's share stays above the 75th percentile of languages.
- **Cost:** removal 1 h + restoration 1 h.
- **Paper text:** R4/R5 and the Yoruba caveat in Section 5.

### R-F Cross-language removal matrix (27 x 27)
- **Question / concern:** how language-specific is removal beyond English and Hindi text?
- **Design:** K64 removal of every language's group evaluated on every language's devtest text, FP and INT4 v1, with activity-matched control per group (draw 0 only to bound cost).
- **Reuse:** `phase1_func_run.py` (pinned; a wrapper loops over texts).
- **Decision rule:** "specific" if the diagonal exceeds every off-diagonal entry of its column in >= 25 of 27 languages at both precisions.
- **Cost:** 27 groups x 27 texts x 2 precisions; removal on one state for 27 own-text cells takes about 1 h, so about 27 h per precision unless batched by text: plan as 4-6 jobs, about 1 day of GPU.
- **Paper text:** a heat-map figure in the appendix; one sentence in Section 4.

### R-G Feature restoration at layer 18
- **Question / concern:** layer 12 holds 41.4% of the restorable gap, layer 18 56.5%; do language features at layer 18 carry more?
- **Design:** select layer-18 language features with the same criterion (Gemma Scope layer-18 16k SAE, dev split), groups and controls as at layer 12, then removal and restoration.
- **Cost:** the full phase-1 selection pipeline plus Q1 stages at a new layer: several GPU days. Heaviest.
- **Paper text:** a new section; belongs to the main-conference paper.

## Priority, bundling and calendar

| Priority | Run | Bundle | When |
|---|---|---|---|
| 1 | R-B | own jobs (2 draws) | after submission, before camera-ready (19 Jan 2027) |
| 2 | R-A + R-C | one v1 job | after submission |
| 3 | R-E | one job (removal + restoration) | after submission |
| 4 | R-F | 4-6 jobs | camera-ready if time, else next paper |
| 5 | R-D | own job | next paper |
| 6 | R-G | project | next paper |

Nothing runs before 14 Dec: the submission is written from the existing results. While the paper is under review, new runs must not change its claims in a way that would make the reviewed version misleading; results go to the camera-ready only within the SRW's rules.

## Pre-specification (to be filled in by the AUTHORS before any job; agents must not fill these in)

| Run | Prediction | Prior | Date and commit |
|---|---|---|---|
| R-A | ____ | ____ | ____ |
| R-B | ____ | ____ | ____ |
| R-C | ____ | ____ | ____ |
| R-D | ____ | ____ | ____ |
| R-E | ____ | ____ | ____ |
| R-F | ____ | ____ | ____ |
| R-G | ____ | ____ | ____ |

The decision rules above are drafts; the authors freeze them (with any edits) in the same commit as the predictions.
