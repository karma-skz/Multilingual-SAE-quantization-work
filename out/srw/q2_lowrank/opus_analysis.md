# Q2 analysis (Opus, 2026-12-08, user-requested) and consequences for Q1/Q3

Descriptive ratios (share / held-out R2, per-language K64-vs-control) are post hoc, computed from `restoration_macro.csv`, `restoration_by_language.csv`, `heldout_r2.csv`. Not in the Holm family.

## 1. What Q2 establishes
- Whole layer-12 residual patch recovers 0.4136 of the gap; best deployable repair (per-language ridge) 0.1459, global ridge 0.1159; best fixed rank-64 oracle 0.1881 per language, 0.1632 global. Full-rank linear prediction from the quantized residual explains only ~0.14 of held-out activation energy (heldout_r2.csv): the damage is mostly not linearly predictable from the INT4 state.
- Pre-registered contrasts: C2.1 d1 0.0152 [0.0129, 0.0173] not supported; C2.2 d2 -0.1196 not supported; C2.3 d3 0.0153 [0.0110, 0.0194] not aligned. 2/8 predictions held.
- "High activation-space R2, low loss recovery" is NOT a general finding: loss share is about 0.55-1.9x held-out R2 across predictive/oracle configs (ridge_global R2 0.141 / share 0.116; oracle_lang_k64 0.210 / 0.188; rrr_lang_k8 0.049 / 0.050). Recovery is low mainly because the fits capture little energy. The specific energy-vs-loss gaps: rank-1 direction (coordinate 334) R2 0.046 vs share 0.0155 (share/R2 rises 0.34, 0.59, 0.72, 0.86 at k=1,2,8,64); global RRR non-monotone (R2 0.027, 0.032, 0.041 vs share 0.024, 0.019, 0.023); SAE error patch R2 0.337 vs share -0.044; SAE code patch R2 0.002 vs share 0.108. Coherent story: damage is high-dimensional, partial fits recover loss roughly in proportion to energy, and the dominant-energy direction is the exception.

## 2. Over-reading risks
- 0.414 is NOT an upper bound: for Yoruba ridge_lang reaches 0.413 vs whole-residual 0.326. Never write "ceiling".
- ridge_lang's advantage is not better fitting (macro R2 0.1409 vs 0.1413) yet recovers more loss (0.146 vs 0.116); CI wide [0.106, 0.190], Yoruba-driven.
- Energy-normalised K64 vs controls: K64 recovers less energy (lower R2 in 24/27 languages) but more loss (higher share in 20/27); share/R2 1.56 vs ~1.1. Post hoc; points opposite to "not aligned"; report, do not hide or promote.
- Holm p-values come from a sentence bootstrap over fixed languages; language-cluster CIs for d1 and d3 are not reported (rrr_lang_k2 alone: [0.023, 0.047]). No ulp floor; refit variance not resampled; "token-specific" is inferred, not tested; "massive activation" is unverified (comparison with literature not done).

## 3. Directions that bear on Q1 and Q3
A. **Energy is not loss at single-direction level (Q1).** Q1 geometry is energy-based. Coordinate 334 holds ~4.6% of damage energy with only 4 nearby decoder rows, so it may sit in the error term and drive anti-alignment. Pair every "error term holds X%" sentence with loss share (rescue_error R2 0.337, share -0.044). CPU after J1: compare share/energy for span vs haar0 vs rdict, group vs nm64; read J1 flip_counts for features 6810, 1041, 4667, 1178. GPU small: recompute per-token geometry with coordinate 334 projected out.
B. **Dense features contaminate selectivity groups and controls.** (Q1 P-E) nm64 controls are energy-matched, which favours dense loss-inert directions, depressing nm64 share and inflating group minus nm64. Smoke: English nm64 draws contain flagged features 3/3, Portuguese 2/3, Hindi 1/3. Pre-declare, before opening Q1 E results, a sensitivity analysis excluding draws with flagged features; check the full controls_q1.json. (Q3/E1) E1 excess harm uses the same manifest control draws; English has 2/3 contaminated (Japanese 1/3). CPU decisive: recompute English and Japanese dE and the Q3 switch measure using only uncontaminated draw 0, pre-declared before Q3 analysis; if English's INT4 harm drop vanishes, "eng" was a control artifact (this cannot explain por/sun; only English K64 contains a flagged feature). GPU small: teacher-forced English NLL with K64 ablated with/without 1041 at FP and INT4. Q3 non-fallback alternative: Portuguese has lowest restorability (whole 0.253, oracle_lang_k64 0.033), English smallest gap (0.066) and lowest ridge_lang share (0.030), Sundanese highest oracle_lang_k64 (0.367); pre-declare an exploratory Spearman of E1 dE vs per-language whole-residual share/gap ("damage lives downstream of layer 12" alternative).
C. **Coordinate 334 across languages.** Feature 6810 mean activation 8.5 (English) to 49.7 (Lao); rms norm is Q1 FVU's most collinear predictor (VIF 57.4). The 334 channel is a candidate hidden driver of the cross-language FVU correlation. GPU small: per-sentence magnitude at coordinate 334 as a covariate in the within-language FVU test (not stored in J1).

## 4. Safe claims
- Whole residual 0.414; best deployable linear repair (per-language ridge) 0.146; best fixed rank-64 subspace 0.188.
- Language conditioning adds 0.015 at rank 2 (CI excludes zero), small against 0.414.
- K64 span restores 0.080 vs 0.065 for activity-matched spans and 0.020 for random 64-d subspaces.
- Dominant damage direction is nearly one residual coordinate in all 27 languages (mean |cos| 0.920); ~4.6% of damage energy, 0.016-0.023 of the gap.
- Activity-matched control sets can include dense high-norm features; disclosed for English.

## 5. Wording traps
"Ceiling"/"upper bound" for 0.414; "no language structure"; "low-rank repair fails" without "static, token-independent"; "token-specific" as tested; "massive activation" before checked; "high activation fit, low loss" stated generally; "language features do not carry damage" without the energy-normalised caveat; "English is the default language"; treating sentence-bootstrap Holm p-values as generalising over languages.
