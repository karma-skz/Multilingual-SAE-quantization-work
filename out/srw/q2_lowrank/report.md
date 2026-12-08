**Status: CLOSED (null/negative); written into both papers on 2026-12-08.** Paper text: `paper/srw/naacl-long/main.tex` (section 'Language Features Do Not Carry the Damage', paragraph 'Is the damage a language-specific low-rank correction?', appendix `app:q2`) and `paper/srw/eacl-short/main.tex` (paragraph 'Restoration localizes the damage', appendix `app:q2`); macros `\qTwo*` in `paper/srw/shared/numbers.tex`.

Note (2026-12-08): the authoritative interpretation and wording constraints (no "ceiling"/"upper bound" for 0.414, "static, token-independent", over-reading risks, safe claims) are in `opus_analysis.md` in this directory; where this report and that file differ on wording, use `opus_analysis.md`.

# Q2 (language-specific low-rank repair of the INT4 layer-12 residual): full run, verdict

Job 120403 (`srw-q2-full-20261208`, all 27 languages, 300 FLORES dev sentences for fitting, 300 devtest sentences for evaluation, GPTQ INT4, Gemma-2-2B, Gemma Scope 16k, layer 12 `blocks.12.hook_resid_post`). All numbers below are copied from the CSVs in this folder (`restoration_macro.csv`, `restoration_by_language.csv`, `contrasts.csv`, `predictions.csv`, `principal_angles.csv`, `heldout_r2.csv`, `fit_cv.csv`, `decision.json`). Interpretation is mine; the outcome labels come from the pre-stated rules (spec `docs/superpowers/plans/2026-12-08-q1-q2-q3-experiment-specs.md` section 4.1, including the 2026-12-08 sentence that "supported"/"aligned" need the CI rule AND Holm rejection in family H-Q2).

## Verdict (plain language, pre-stated rules applied exactly)

- **C2.1 (language-conditional): NOT SUPPORTED.** d1 = share(rrr_lang_k2) - share(rrr_global_k2) = 0.0152 (95% CI 0.0129 to 0.0173; Holm p 0.0030, rejected). The CI excludes zero but the point estimate is below the pre-stated margin of 0.03, so the rule says "not supported". Allowed wording from the spec: "no language-conditional low-rank structure at layer 12 beyond a global correction". Honest qualifier (not a post-hoc re-labelling): the data show a small positive gain from conditioning on language (about 1.5 points of the share at rank 2; descriptive contrasts at other ranks are also positive: rank 8 0.0269, rank 64 0.0451, full-rank ridge 0.0301), just well below the margin the rule demanded at rank 2. Reframing (user feedback 2026-12-08): the 0.03 is a pre-registered practical-significance threshold chosen before data, not a substantive criterion; the headline is effect size against the whole-residual ceiling. A paper sentence should say "language conditioning adds a small but nonzero 0.015 of the loss-gap share at rank 2 (distinguishable from zero), against 0.414 for the whole residual", not "no language structure". Per decision D-2 the "global" fit uses the equal-weight language-mixture covariance, so C2.1 means "gain beyond one global affine/low-rank map fitted to the mixture", not "no language structure".
- **C2.2 (low-rank, oracle): NOT SUPPORTED.** d2 = share(oracle_lang_k8) - 0.5 x share(rescue_full) = -0.1196 (95% CI -0.1256 to -0.1131; Holm rejected, i.e. the contrast is reliably NEGATIVE). Rank 8 per language recovers 0.0872 of the gap (language-cluster CI 0.0634 to 0.1129) against 0.4136 for the whole-residual patch; even rank 64 per language recovers 0.1881. Allowed wording: "the restorable damage is high-dimensional and token-specific (dense corrections stay far below the whole-residual patch)". Caveat: this holds for subspaces that are fixed across tokens (a static top-k eigen-subspace of the damage second moment); a token-dependent selection of directions is not tested.
- **C2.3 (alignment with the language features): NOT ALIGNED (rule outcome), with a small positive residue.** d3 = share(k64span) - mean share(ctrlspan) = 0.0153 (95% CI 0.0110 to 0.0194; Holm p 0.0030, rejected). The upper bound 0.0194 is below the 0.03 margin, so the pre-stated label is "not aligned"; the title flag (`title_flag`) is false and "Do Not Carry Its Damage" is not contradicted by this rule. But note two things the paper must not hide: the K64 span restores 0.0800 of the gap (language-cluster CI 0.0661 to 0.0949), which is above both the pre-stated prediction (k64span <= 0.05) and the activity-matched control spans (0.0647), and any 64 decoder directions (controls) restore about three times what 64 random directions do (randsub_k64 0.0203). The damage subspace overlaps the K64 span LESS than it overlaps the control spans on average (see principal angles below).
- **Outcome row of the spec**: C2.1 not supported AND C2.2 not supported, C2.3 not aligned. The sharpest wording ("language-specific and low-rank but not in the language features") is therefore NOT available. What the data support: at layer 12 the restorable INT4 damage is high-dimensional and mostly token-specific; language conditioning helps only a little; the K64 span is not the carrier (a feature-aligned span recovers a few points more than same-size control spans, far below the whole-residual patch). This is the "C2.1 not supported + C2.2 not supported" row, both with the caveats above.
- **Predictions (pre-stated, `predictions.csv`): 2 of 8 rows hold.** Held: share(mean_global) in [0.02, 0.05] (0.0253); share(mean_lang) >= share(mean_global) (difference 0.0088); and nothing else. Missed: rrr_global_k8 0.0227 (predicted 0.10-0.20), rrr_lang_k8 0.0496 (0.15-0.30), rrr_lang_k2 0.0341 (0.10-0.20), k64span 0.0800 (<= 0.05), d1 >= 0.03 (0.0152), k64span <= ctrlspan_mean (difference +0.0153). The deployable predictive repairs are much weaker than predicted: the best deployable correction (full-rank ridge, language-specific) recovers 0.1459 of the gap and the best rank-restricted one (rrr_lang_k64) 0.0868. Of note, rrr_global_k8 (0.0227) and rrr_global_k2 (0.0190) are not above the plain global mean shift (0.0253), and the global shares are not monotone in rank (k1 0.0242, k2 0.0190, k8 0.0227, k64 0.0417); a predictive low-rank map of the INT4 residual does not buy more than a constant shift until rank 64.

Reading in one paragraph: of the 0.4136 of the INT4 loss gap that patching the whole FP residual at layer 12 recovers, a constant shift recovers about 0.03, a ridge regression from the quantized residual (a deployable repair, held-out activation R2 0.141) recovers 0.116 (global) to 0.146 (per language), and the best oracle fixed rank-64 subspace recovers 0.163 (global) to 0.188 (per language). Language conditioning adds at most a few points at any rank, and the language's own K64 decoder span is only marginally better than same-size spans of other features. The damage is spread over many directions.

## Gates, resources, anomalies

- sacct 120403 COMPLETED 03:57:41, ExitCode 0:0; `GPU 0: NVIDIA GeForce RTX 2080 Ti`; `meta_q2.complete` true, `full_data` true, `soft_gate_failures` [] .
- `gates.json`: all 13 gates `ok: true` (G-MANIFEST, G-DISJ, G-ART, G-SPLIT, G-HOOK, G-THR, G-STATE-fit, G-STATE-fit-restore, G-FVU, G-STATE-eval, G-BRIDGE, G-STATE-eval-restore, G-DONOR); no false, null or skipped gate. G-BRIDGE was bitwise-identical and `macro_ok` true (27-language macro shares all 0.1076, error -0.0441, full 0.4136, tolerance 0.002, `macro_off` []). In the analysis the same three reference shares are reproduced (rescue_all 0.1076, rescue_error -0.0441, rescue_full 0.4136).
- Memory: sacct MaxRSS 30,844,376 KB (about 29.4 GiB of the 40G request); in-process `max_rss_gb` 20.34. GPU peak `peak_gpu_gb` 10.175 (RTX 2080 Ti has 11 GB; the smoke job had 8.87; this is close to the limit but no OOM).
- Per-stage seconds (`stages.json`): fit 1223.8, fp_none (FP donor and FVU) 616.6, eval bounds 1504.3, mean 965.8, ridge 968.2, rrr 2564.6, oracle 2566.1, spans 2300.3; whole q2 process `meta.seconds` 12958.7 (3.60 h) inside a 3:57:41 job (the remainder is the GPTQ INT4 artifact build and model load).
- Anomalies / things to know: (1) No ulp-jitter floor was passed (`--floor` omitted: job J1 has not produced one), so no configuration is flagged `within_ulp_floor`; the smallest effects (randsub_k2 0.0007, randsub_k8 0.0020, oracle_global_k1 0.0155) should not be interpreted until the floor exists. (2) For eng_Latn two of the three control spans (ctrlspan1, ctrlspan2) overlap the English rank-1 oracle direction as strongly as the K64 span does (oracle_V k=1 overlap 0.919 and 0.919 against 0.909 for the K64 span; ctrlspan0 0.035). English K64 span share 0.0743 is below all three control spans (0.0937, 0.0822, 0.0784), i.e. for English the K64 span is not better than same-size controls, and the English control draws are not independent of the dominant damage direction. Not investigated further. (3) rank-64 predictive RRR is better than rank 8 (rrr_lang_k64 - rrr_lang_k8 = 0.0372, CI 0.0348 to 0.0398), so there is no rank-64 overfitting signature; the plateau is not reached at 64. (4) The between-language share of tr(C_zz) that decision D-2 asks to report is NOT in the job outputs (`q2_fits.pt` stores no covariances); it was not computed.

## Main tables

Shares are the share of the 4-bit loss gap recovered (INT4 recipient with a layer-12 correction, FP donor, FLORES devtest, 27 languages x 300 sentences), macro-averaged over languages. "language-cluster CI" resamples languages (the interval to use for claims about languages in general); "sentence bootstrap CI" resamples sentences within the fixed 27 languages. `predictive` configurations are deployable (no FP model at test time); `oracle` configurations use the FP residual at test time and are localization measures only; `reference` rows are the earlier bridge configurations. Per-language min/max use only languages with a defined share (`share_defined`).

| config | kind | macro share | 95% CI language-cluster | 95% CI sentence bootstrap | per-language min (lang) | per-language max (lang) |
|---|---|---|---|---|---|---|
| mean_global | predictive | 0.0253 | [0.0209, 0.0297] | [0.0227, 0.0279] | -0.0030 (sun) | 0.0505 (zho) |
| mean_lang | predictive | 0.0341 | [0.0294, 0.0391] | [0.0314, 0.0368] | 0.0133 (ukr) | 0.0603 (ibo) |
| ridge_global | predictive | 0.1159 | [0.1009, 0.1328] | [0.1085, 0.1230] | 0.0638 (fra) | 0.2493 (yor) |
| ridge_lang | predictive | 0.1459 | [0.1056, 0.1895] | [0.1395, 0.1521] | 0.0297 (eng) | 0.4134 (yor) |
| rrr_global_k1 | predictive | 0.0242 | [0.0197, 0.0285] | [0.0216, 0.0269] | -0.0089 (sun) | 0.0489 (zho) |
| rrr_lang_k1 | predictive | 0.0320 | [0.0250, 0.0397] | [0.0288, 0.0350] | -0.0059 (por) | 0.0791 (yor) |
| rrr_global_k2 | predictive | 0.0190 | [0.0146, 0.0232] | [0.0160, 0.0217] | -0.0042 (sun) | 0.0415 (ind) |
| rrr_lang_k2 | predictive | 0.0341 | [0.0228, 0.0474] | [0.0305, 0.0376] | -0.0227 (por) | 0.1350 (hau) |
| rrr_global_k8 | predictive | 0.0227 | [0.0170, 0.0279] | [0.0194, 0.0258] | -0.0145 (por) | 0.0436 (yor) |
| rrr_lang_k8 | predictive | 0.0496 | [0.0320, 0.0698] | [0.0452, 0.0536] | -0.0257 (eng) | 0.1707 (yor) |
| rrr_global_k64 | predictive | 0.0417 | [0.0333, 0.0499] | [0.0375, 0.0459] | -0.0134 (por) | 0.0848 (yor) |
| rrr_lang_k64 | predictive | 0.0868 | [0.0605, 0.1172] | [0.0818, 0.0916] | -0.0086 (por) | 0.2633 (yor) |
| oracle_global_k1 | oracle | 0.0155 | [0.0127, 0.0180] | [0.0136, 0.0174] | -0.0069 (amh) | 0.0290 (zho) |
| oracle_lang_k1 | oracle | 0.0230 | [0.0172, 0.0298] | [0.0209, 0.0251] | -0.0016 (amh) | 0.0667 (hau) |
| oracle_global_k2 | oracle | 0.0344 | [0.0279, 0.0403] | [0.0313, 0.0375] | -0.0072 (sun) | 0.0639 (zho) |
| oracle_lang_k2 | oracle | 0.0514 | [0.0402, 0.0649] | [0.0479, 0.0551] | 0.0177 (deu) | 0.1481 (hau) |
| oracle_global_k8 | oracle | 0.0630 | [0.0538, 0.0722] | [0.0589, 0.0668] | 0.0143 (por) | 0.1131 (yor) |
| oracle_lang_k8 | oracle | 0.0872 | [0.0634, 0.1129] | [0.0823, 0.0925] | -0.0084 (por) | 0.2250 (yor) |
| oracle_global_k64 | oracle | 0.1632 | [0.1417, 0.1850] | [0.1563, 0.1701] | 0.0416 (por) | 0.2771 (sun) |
| oracle_lang_k64 | oracle | 0.1881 | [0.1552, 0.2218] | [0.1811, 0.1947] | 0.0332 (por) | 0.3670 (sun) |
| k64span | oracle | 0.0800 | [0.0661, 0.0949] | [0.0762, 0.0838] | 0.0197 (spa) | 0.1845 (yor) |
| ctrlspan0 | oracle | 0.0656 | [0.0589, 0.0727] | [0.0625, 0.0691] | 0.0317 (rus) | 0.1109 (sun) |
| ctrlspan1 | oracle | 0.0632 | [0.0556, 0.0710] | [0.0600, 0.0664] | 0.0168 (por) | 0.1120 (sun) |
| ctrlspan2 | oracle | 0.0654 | [0.0586, 0.0724] | [0.0619, 0.0690] | 0.0251 (rus) | 0.1126 (sun) |
| ctrlspan_mean | oracle | 0.0647 | [0.0581, 0.0718] | [0.0616, 0.0679] | 0.0304 (rus) | 0.1118 (sun) |
| randsub_k2 | oracle | 0.0007 | [-0.0005, 0.0019] | [-0.0006, 0.0020] | -0.0052 (vie) | 0.0056 (rus) |
| randsub_k8 | oracle | 0.0020 | [0.0005, 0.0035] | [0.0006, 0.0033] | -0.0063 (spa) | 0.0094 (yor) |
| randsub_k64 | oracle | 0.0203 | [0.0177, 0.0226] | [0.0184, 0.0222] | 0.0011 (por) | 0.0307 (tel) |
| rescue_full | reference | 0.4136 | [0.3836, 0.4430] | [0.4020, 0.4243] | 0.2525 (por) | 0.5733 (tam) |
| rescue_all | reference | 0.1076 | [0.0767, 0.1343] | [0.0939, 0.1194] | -0.1504 (lao) | 0.2311 (hau) |
| rescue_error | reference | -0.0441 | [-0.0675, -0.0206] | [-0.0557, -0.0333] | -0.1988 (lao) | 0.0597 (ind) |
| rescue_K64@{code} | reference | 0.0197 | [0.0102, 0.0328] | [0.0165, 0.0228] | -0.0061 (kan) | 0.1217 (yor) |
(`rescue_K64@{code}` is the old per-language K64 feature-group patch, shown as a reference.)

### Pre-stated contrasts (family H-Q2, Holm over 3; `contrasts.csv`)

| contrast | definition | point | 95% CI | p (Holm) | Holm reject | rule label |
|---|---|---|---|---|---|---|
| C2.1 | share(rrr_lang_k2) - share(rrr_global_k2) | 0.0152 | [0.0129, 0.0173] | 0.0030 | True | not_supported (point < 0.03) |
| C2.2 | share(oracle_lang_k8) - 0.5 x share(rescue_full) | -0.1196 | [-0.1256, -0.1131] | 0.0030 | True | not_supported (CI lower bound < 0) |
| C2.3 | share(k64span) - mean share(ctrlspan) | 0.0153 | [0.0110, 0.0194] | 0.0030 | True | not_aligned (upper bound < 0.03) |

Bootstrap p floor is 1/1000 resamples (0.0010; Holm x3 = 0.0030): "rejected" means no resample crossed zero.

### Principal-angle overlap (`principal_angles.csv`, macro mean over 27 languages)

Overlap ov(A, B) = |U_A^T U_B|_F^2 / min(k_A, k_B) between the language's damage subspace (oracle V_k = top-k eigenvectors of the damage second moment; rrr U_k = the predictive map's output subspace) and the K64 decoder span vs the three activity-matched control spans. Random-subspace expectation 64/2304 = 0.0278.

| subspace | k | mean overlap with K64 span | mean overlap with control spans (mean of 3) | random expectation | languages (of 27) with K64 overlap > control mean |
|---|---|---|---|---|---|
| oracle_V | 1 | 0.0501 | 0.0655 | 0.0278 | 2 |
| oracle_V | 2 | 0.0717 | 0.0953 | 0.0278 | 5 |
| oracle_V | 8 | 0.1236 | 0.1612 | 0.0278 | 5 |
| oracle_V | 64 | 0.1006 | 0.1336 | 0.0278 | 2 |
| rrr_U | 1 | 0.0300 | 0.0452 | 0.0278 | 2 |
| rrr_U | 2 | 0.0536 | 0.0600 | 0.0278 | 6 |
| rrr_U | 8 | 0.0685 | 0.0782 | 0.0278 | 7 |
| rrr_U | 64 | 0.0638 | 0.0734 | 0.0278 | 4 |
The damage subspaces overlap the K64 span less than they overlap the control spans on average, and at most 7 of 27 languages have a larger overlap with the K64 span than with the control mean. All overlaps are above the random expectation (0.0278), i.e. decoder-direction spans in general share some structure with the damage, but the language's own features are not special. (Largest K64 overlaps at k = 8: eng 0.317, yor 0.302, sun 0.219; see the CSV.)

### Held-out activation-space R2 (`heldout_r2.csv`; 1 - sum|dx - delta|^2 / sum|dx|^2 on devtest)

| config | kind | held-out activation-space R2 (macro mean over languages) | pooled |
|---|---|---|---|
| mean_global | predictive | 0.0136 | 0.0132 |
| mean_lang | predictive | 0.0185 | 0.0185 |
| ridge_global | predictive | 0.1413 | 0.1414 |
| ridge_lang | predictive | 0.1409 | 0.1525 |
| rrr_global_k1 | predictive | 0.0272 | 0.0264 |
| rrr_lang_k1 | predictive | 0.0314 | 0.0316 |
| rrr_global_k2 | predictive | 0.0318 | 0.0306 |
| rrr_lang_k2 | predictive | 0.0367 | 0.0367 |
| rrr_global_k8 | predictive | 0.0413 | 0.0399 |
| rrr_lang_k8 | predictive | 0.0493 | 0.0498 |
| rrr_global_k64 | predictive | 0.0625 | 0.0609 |
| rrr_lang_k64 | predictive | 0.0805 | 0.0843 |
| oracle_global_k1 | oracle | 0.0460 | 0.0456 |
| oracle_lang_k1 | oracle | 0.0476 | 0.0473 |
| oracle_global_k2 | oracle | 0.0583 | 0.0578 |
| oracle_lang_k2 | oracle | 0.0644 | 0.0643 |
| oracle_global_k8 | oracle | 0.0876 | 0.0877 |
| oracle_lang_k8 | oracle | 0.0989 | 0.0999 |
| oracle_global_k64 | oracle | 0.1905 | 0.1930 |
| oracle_lang_k64 | oracle | 0.2101 | 0.2158 |
| k64span | oracle | 0.0513 | 0.0513 |
| ctrlspan0 | oracle | 0.0572 | 0.0585 |
| ctrlspan1 | oracle | 0.0585 | 0.0593 |
| ctrlspan2 | oracle | 0.0603 | 0.0605 |
| randsub_k2 | oracle | 0.0008 | 0.0008 |
| randsub_k8 | oracle | 0.0032 | 0.0032 |
| randsub_k64 | oracle | 0.0275 | 0.0276 |
| rescue_full | reference | 1.0000 | 1.0000 |
| rescue_all | reference | 0.0022 | -0.0028 |
| rescue_error | reference | 0.3367 | 0.3289 |
Fit-time cross-validated ridge R2 on dev (`fit_diagnostics.json`, `fit_cv.csv`): global 0.1390 (chosen c 0.01), mean-only 0.0140; per-language ridge R2 ranges from 0.0871 (pol) to 0.3286 (lao), chosen c 1.0 for 17 languages and 0.1 for the 10 low-resource or non-Latin/low-token ones listed in the JSON. Activation-space R2 and loss share are different quantities: e.g. oracle_global_k64 has R2 0.1905 and share 0.1632, ridge_global has R2 0.1413 and share 0.1159, rescue_error (patching the error component) has R2 0.3367.

## What these CIs do not cover

- Note: the CIs do not include GPTQ-seed variance (one artifact, sha256 `e595f8af...`); this is not treated as a paper limitation.
- Layer 12 only and one model (Gemma-2-2B); other layers and Gemma-2-9B are not tested. (Single GPTQ artifact, single SAE and FLORES-only data are standard in mechanistic interpretability and are no longer listed as limitations in the papers; the language-cluster CI covers language sampling within these 27 languages.)
- Upper blocks stay quantized: even the whole-residual patch recovers only 0.4136 of the gap.
- The CIs are sentence-level (and language-cluster) bootstrap on a fixed fit; refitting on another draw of 300 dev sentences is not resampled. The ridge penalty and fold assignment are fixed by the CV rule.
- Meaning of C2.1 (decision D-2): the global comparator is fitted to the equal-weight language mixture covariance, so d1 measures the gain from language conditioning beyond one mixture-fitted map. It is not a test of "language structure exists"; a mixture covariance already contains between-language structure. The between-language share of tr(C_zz) was not computed (not stored in the job output).
- Static subspaces: C2.2 tests token-independent subspaces; a token-dependent or nonlinear correction is not covered. Oracle rows (oracle_*, k64span, ctrlspan, randsub) are localization measures, not repairs.
- INT6 was not run (Q2 is GPTQ INT4 only; INT6 has no defined share). No ulp-jitter floor from J1 was applied (J1 not finished at analysis time).
- Multiple comparisons: Holm is applied to the 3 primary contrasts only; all other contrasts and the prediction table are descriptive.

## Provenance

- Job: Slurm 120403, name `srw-q2-full-20261208`, COMPLETED 03:57:41, node GPU `NVIDIA GeForce RTX 2080 Ti`; log `/home2/karma/duan-verify/logs/gptq-120403.out`; Ada out dir `/home2/karma/duan-verify/out/phase1/srw-q2-full-20261208`.
- Snapshot: `repo_srw_20261208e`, commit string `dc090fe45fe457eb24e8af881cd10144e0008cdf+plain-copy-uncommitted-srw-20261208e`; spec sha256 (meta) `a78b6f0def023968eb4c0fea624dba02355f8dfd4ed890ae4ee338ab6b1d8cae`; run fingerprint `4bf48893bf983b70ee39079ab10320d985912e785a57dd5acd4710f9d5e239fb`; GPTQ INT4 artifact sha256 `e595f8af1cb47de7f01b42c1b646bdc5f3b076f52d34ec1ed64430e9045b3ae5`.
- wandb: project `anlp-project`, run id `edd7391f` (name `srw-q2-120403`), synced from the Ada login node 2026-12-08.
- HF dataset repo `karma-skz/always-late-artifacts`, path prefix `srw/q2_full_120403/`, commit `035c3f0c0f5aac7e19adb9e87676fc5ba3335b3c`, 15 files (256.5 MB), `verify` ok (no missing, no size mismatch); per-upload manifest `srw/q2_full_120403/MANIFEST.sha256` sha256 `3e50f7f4f0a01fce63780027d4415041d3154f1b3214a817099e52e1c5e76cf7`; spec `reports/g0/hf_spec_srw_q2_full.json`. `q2_ridge_full.pt` (923,523,561 bytes, above the 500 MB threshold) was NOT uploaded.
- Local copy: `/home/karma/Documents/ANLP/project/transfer_runs/srw-q2-full-120403`. sha256 verified against `stages.json` for every file except `q2_ridge_full.pt` (see below):

| file | sha256 |
|---|---|
| q2_fits.pt | 1bf02beec72426c395478368eaf1a3162df499ae50b337767300e87bacbe41d0 |
| fit_diagnostics.json | e3369bdeb4586c65c4daac67e0325f592bbf662f47800bb422649b804f176775 |
| fvu_FP.json | 60fa24b99ba4f2968498bbb1b4b90cc318248a75cebd1b1a2367e12e99b803f5 |
| restore_FP_none.pt | ff0caf21025b56acc275c5eaa87df4fdda3e7b7325d7d937f96f2c2bd6bc6704 |
| restore_INT4_q2_bounds.pt | 20687bf8007256a8d79e777274250699aba23607fd9b31131faeb2644bcf3297 |
| restore_INT4_q2_mean.pt | 37c7a23b8541fc40919f7f4437ac55ae32ae0fb5e1b23c7da09f3c0716eeff29 |
| restore_INT4_q2_ridge.pt | 8cf58a1ee1413a56d034c45b1642aa51e8d4934d8630ba2ab8367b16b66a4f9b |
| restore_INT4_q2_rrr.pt | 003e222394ed08055e2f0a37f617da39342be2c2eaab9d8a7f768f97a2d8b4aa |
| restore_INT4_q2_oracle.pt | 007c9c85e1822a95d286f27164763d6e7cfc80d1564fcd09853680efd7565f93 |
| restore_INT4_q2_spans.pt | 2bae6174ef4d96e44316d0d07a49f90f7038c3370cc18d9a676ffe86e774f6b0 |
| gates.json | 4d942a1fa35ee2fc396fc977afc5f65422ea51f295e7f164210357f282740a18 |
| meta_q2.json | ee7bc0ff2a330d720101959455ddd4810b023e4744de5dae9d8b3e514d1b25ce |
| stages.json | 31595e469c209a66fa000a9681aa3f78a4be1d18e590818506ab5e343acee9c8 |
| weights_manifest.json | ba272527698a4715390e1a696753d7ed3ecb564de344d369b1e861e6e863e3ed |
| gpu_mem.log | 18e46d354cc8d3bec175cc006a8b338aab4f731b3335f7122cc3213b59702d9c |

- `q2_ridge_full.pt` (not used by the analysis): `stages.json` sha256 `954fc1822e9ce5a0274c12ee98541219cd2643898d180f735963cabbabcf5b95`; sha256 recomputed on Ada equals it. The laptop link to Ada ran at about 0.15 to 0.4 MB/s, so the local copy of this 923 MB file was NOT complete when this report was written (chunked fetch still running). Status of the local copy is recorded in `progress.md`.
- Analysis: `scripts/g0/srw/q2_analysis.py` (`python -m srw.q2_analysis --job <transfer dir> --out out/srw/q2_lowrank`, run from `scripts/g0`, default n_boot and seed, no `--floor`); input and output sha256s and code sha256s are in `provenance.json` (outputs listed there include the CSVs and `decision.json`; `report.md` is not hashed in it). No wandb run was created for the analysis step itself.
