# Experiment D: GPTQ calibration seeds and a norm-matched weight-noise control (spec 9.4)

2026-12-10, Claude Opus 5.5. Pre-registration: spec section 9.4 in `docs/superpowers/plans/2026-12-08-q1-q2-q3-experiment-specs.md` (committed 934903b, before any D job). Plan: `docs/superpowers/plans/2026-12-09-experiment-d-seeds-and-noise.md`.

## Verdicts

- **Gate G-FP: passed exactly.** The FP rerun in job 121979 gives every language's E_fp equal to E1's (max |diff| 0.0). Re-analysing the E1 GPTQ-v1 item file against this FP file also reproduces E1 to the last digit (E_q, dE, L_fp and L_q all have max |diff| 0; median dE +0.0224 [0.0063, 0.0693]).
- **Rule S (seeds): direction replicates.** GPTQ-s2 median dE +0.0328, language-cluster 95% CI [0.0146, 0.0784]. GPTQ-s3 +0.0176 [0.0113, 0.0749]. Both lower bounds are above 0. Keep "rises modestly at 4 bits".
- **Rule N (noise, primary n0): generic perturbation.** The mean-over-GPTQ-states minus noise has median Delta -0.126 [-0.248, -0.046], so the CI lies below 0 and rule 1 does not fire. The noise state's own median dE is +0.163 [0.051, 0.320], a CI above 0, so rule 2 fires. Norm-matched Gaussian weight noise also raises the language group's excess harm, by more than GPTQ does. The rise is therefore not GPTQ-specific. Write "4-bit weight perturbation" (or "under GPTQ, as under norm-matched Gaussian weight noise").
- **Replication (n1): agrees.** Delta -0.096 [-0.186, -0.031]; noise median dE +0.137 [0.037, 0.283]; also "generic perturbation".
- **Prior (before data).** Rule S: direction replicates 0.6, which held. Rule N: generic 0.45, GPTQ-specific 0.20, inconclusive 0.35; generic held.

## Required caveat: matched on norm, not on damage

The noise states were matched to GPTQ-v1 matrix by matrix on Frobenius norm (G-NORM ratios 1.00003-1.0014). They damage the model far more: the median loss gap L_q - L_FP is 0.60 nats/token under noise against 0.13 under GPTQ, about 4.6 times as large. So "noise raises excess harm more than GPTQ" partly reflects more damage. Descriptively, the median per-language dE/gap is 0.30 (n0) and 0.26 (n1) against 0.15-0.24 for the three GPTQ states, which is the same order of magnitude. This was not a pre-registered test, and no loss-matched noise level was run. The defensible claim is that a modest rise in the group's excess harm accompanies 4-bit-scale weight perturbation in general; D gives no evidence of a GPTQ-specific mechanism. Whether GPTQ produces less rise per unit of damage than noise is open.

## Tables

Per state, each analysed against the FP file of job 121979 by the unchanged `srw/run_e1_amplification.run` (B = 10,000, seed 0). Up/down counts are point dE signs; Holm counts are the per-language Holm family of each state. Full table: `states_summary.csv`.

| state | median dE [lang-cluster 95% CI] | up / down | Holm up / down | median ratio | median loss gap | median dE/gap |
|---|---|---|---|---|---|---|
| GPTQ-v1 (E1) | +0.0224 [0.0063, 0.0693] | 23 / 4 | 18 / 3 | 1.223 | 0.126 | 0.191 |
| GPTQ-s2 | +0.0328 [0.0146, 0.0784] | 24 / 3 | 22 / 2 | 1.171 | 0.132 | 0.236 |
| GPTQ-s3 | +0.0176 [0.0113, 0.0749] | 22 / 5 | 17 / 2 | 1.142 | 0.134 | 0.151 |
| NOISE4-n0 | +0.1635 [0.0508, 0.3199] | 22 / 5 | 22 / 3 | 2.247 | 0.601 | 0.299 |
| NOISE4-n1 | +0.1373 [0.0366, 0.2826] | 23 / 4 | 22 / 3 | 1.708 | 0.607 | 0.259 |

Descriptives (`descriptives.json`):
- Spearman of per-language dE between GPTQ states: v1-s2 0.845, v1-s3 0.620, s2-s3 0.716.
- 23 of 27 languages have the same dE sign in all three GPTQ states.
- Holm-negative languages: v1 eng, por, sun; s2 eng, sun; s3 lao, sun; n0 por, spa, sun; n1 deu, spa, zho. So the "three falling languages" (eng, por, sun) are only partly stable across calibration draws: sun falls in all three GPTQ states, eng in two, por in one.

Pool overlap (`pool_overlap.csv`): article-id Jaccard index of the s2 and s3 pools with v1 has median 0.0 and maximum 0.022, so the seeds really are different calibration texts.

## What these CIs do not cover

One model (Gemma-2-2B), one layer's SAE, 4 bits only (no INT6 seeds), two noise draws, noise matched on weight norm and not on loss damage, and the FLORES devtest sentences reused from E1 (exploratory with respect to that reuse, as E1). The language-cluster CI treats the 27 languages as a sample; it does not cover between-artifact variation beyond the three GPTQ states shown.

## Provenance

- Code: `scripts/g0/srw/d_pool.py`, `d_noise.py`, `d_run.py`, `d_entry.py`, `d_analysis.py`, `srw_ada/run_gptq_alt.sbatch` (36 tests, pass locally and on Ada); frozen code unchanged. Ada snapshot `phase1/repo_srw_20261209l`.
- Calibration pools: `reports/gptq_extension/calibration_freeze_s2.json` (salt gptq-calibration-v1-seed2, pool sha256 23b626c7487e...) and `_s3.json` (seed3, ea60e3e6d969...). Both complete with 221,184 tokens, parameters identical to v1 except the salt. Artifact freezes `artifact_hashes_s2.json` (cc43b27b..., recorded by smoke 121922 and checked by 121979 on another node) and `artifact_hashes_s3.json` (ca4fa117..., recorded by 121980).
- GPTQ-v1 item file: HF `runs/gptq-extension/stage3_f5_gain/gptq-func-eval-int4/func_lm_eval_INT4.pt`, sha256 516f049f22cd3f3c942d53cbce549eac596621b0d3f9a47a8eeadd028f693dd0 (equal to the HF LFS etag).
- Smokes (8 sentences, not analysed): 121922 (GPTQ-s2, wandb cb6d802d), 121923 (NOISE4-n0, wandb 57b72e6d).
- GPTQ-s2 (and FP): Slurm job 121979 (`srw-d-s2-full-20261209`), items `func_lm_eval_FP.pt` c0ca15da9aeabdd0..., `func_lm_eval_INT4.pt` 59f4c1c6d49b8be7...; pool 23b626c7487e495d..., artifact cc43b27b3c0708e7...; HF `srw/d_gptq_s2_121979/` commit 173f4001cf73, manifest sha256 73cc009041ac09aa8b1800f13de713a52b7953a87a9803f67956b0105b86dd28; wandb 2fb7ed1b.
- GPTQ-s3: Slurm job 121980 (`srw-d-s3-full-20261209`), items `func_lm_eval_INT4.pt` d01e9c46c441d9bf...; pool ea60e3e6d9697a75..., artifact ca4fa1175fa9c108...; HF `srw/d_gptq_s3_121980/` commit 2a510d8aab0e, manifest sha256 5b2d7a3b46b1c2da3cb8e8a291cc8edc708955a349b5f9dd7bc8f79a59a6e7b4; wandb 259c3df5.
- NOISE4-n0: Slurm job 122108 (`srw-d-n0-full-20261209`), items `func_lm_eval_INT4.pt` 05e052ceb79cd0f6...; pool 543234593913c443..., artifact e595f8af1cb47de7...; noise seed 0, artifact fff9a44c5921bf5d..., G-NORM ratios 1.00003-1.00140, built on GPTQ-v1 e595f8af1cb47de7...; HF `srw/d_noise_n0_122108/` commit e60f8e7a412a, manifest sha256 5240c15d229f0efba678445b70eefef77d06d21e98426c65184bbd2ac9576eb0; wandb d9acf227.
- NOISE4-n1: Slurm job 123299 (`srw-d-n1-full-20261209`), items `func_lm_eval_INT4.pt` 31b4b2594b4e90e2...; pool 543234593913c443..., artifact e595f8af1cb47de7...; noise seed 1, artifact b47d1c97e1078991..., G-NORM ratios 1.00003-1.00142, built on GPTQ-v1 e595f8af1cb47de7...; HF `srw/d_noise_n1_123299/` commit 96a6dfa73d74, manifest sha256 47d960353ae01abf0c9d0b4d5fea200dfd213c4bc8cf031c5da07d2e3defefee; wandb cc98af9d.
- Commands: per state `run_e1_amplification.run(<121979 FP>, <state INT4>, out/srw/d_seeds_noise/<state>, 10000, 2000, 250, 0)`; then `python -m srw.d_analysis --state GPTQ-v1=... --state GPTQ-s2=... --state GPTQ-s3=... --state NOISE4-n0=... --state NOISE4-n1=... --e1-language-level out/srw/e1_amplification/gptq_int4/language_level.csv --out out/srw/d_seeds_noise`.
