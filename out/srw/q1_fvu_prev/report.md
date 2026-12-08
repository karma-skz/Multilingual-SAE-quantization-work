# Q1 cross-language FVU analysis (exploratory)

Verdict first; every number below was computed by `scripts/g0/srw/q1_fvu.py` from the files listed under Provenance.

## INT4

**Exploratory (the rho of about 0.93 was seen before this analysis was specified).** At INT4, across 27 languages, the Spearman correlation between FP FVU and the interaction I = share(full) - share(all) - share(error) is 0.93 (95 % language-cluster CI 0.81 to 0.97).

The three predictors are NOT separable across languages: the largest VIF is 57.4 (rms_norm); limit 10.

Per the pre-specified rule the partial correlations are therefore **not identifiable across languages** (they are tabulated below for transparency only; the nominal partial rho for FVU is 0.74, CI 0.29 to 0.86). The across-language correlation cannot be attributed to SAE reconstruction quality rather than to fertility or residual norm; only the within-language test (needs job J1) can separate them.

Languages with a missing share (gap lower bound <= 0.02 rule in the source): 0 of 27.

### Predictor collinearity (Spearman among FP FVU, tokens per sentence, rms norm; VIF on ranks)

| predictor | fvu | tok_per_sent | rms_norm |
|---|---|---|---|
| fvu | 1.000 | 0.974 | -0.987 |
| tok_per_sent | 0.974 | 1.000 | -0.982 |
| rms_norm | -0.987 | -0.982 | 1.000 |

| predictor | vif |
|---|---|
| fvu | 40.19 |
| tok_per_sent | 28.21 |
| rms_norm | 57.38 |

### Correlations with restoration outcomes (95 % language-cluster bootstrap CI, B=2000, seed 4)

| outcome | predictor | kind | n | point | lo | hi |
|---|---|---|---|---|---|---|
| share_full | fvu | spearman | 27 | 0.73 | 0.49 | 0.88 |
| share_full | fvu | partial | 27 | 0.33 | -0.03 | 0.57 |
| share_full | tok_per_sent | spearman | 27 | 0.69 | 0.44 | 0.84 |
| share_full | tok_per_sent | partial | 27 | -0.03 | -0.32 | 0.33 |
| share_full | rms_norm | spearman | 27 | -0.70 | -0.86 | -0.46 |
| share_full | rms_norm | partial | 27 | 0.13 | -0.27 | 0.39 |
| share_all | fvu | spearman | 27 | -0.14 | -0.53 | 0.32 |
| share_all | fvu | partial | 27 | 0.02 | -0.25 | 0.24 |
| share_all | tok_per_sent | spearman | 27 | -0.13 | -0.52 | 0.34 |
| share_all | tok_per_sent | partial | 27 | 0.07 | -0.19 | 0.35 |
| share_all | rms_norm | spearman | 27 | 0.15 | -0.31 | 0.54 |
| share_all | rms_norm | partial | 27 | 0.09 | -0.23 | 0.40 |
| share_error | fvu | spearman | 27 | -0.75 | -0.92 | -0.43 |
| share_error | fvu | partial | 27 | -0.34 | -0.63 | 0.06 |
| share_error | tok_per_sent | spearman | 27 | -0.67 | -0.91 | -0.29 |
| share_error | tok_per_sent | partial | 27 | 0.38 | -0.27 | 0.60 |
| share_error | rms_norm | spearman | 27 | 0.73 | 0.41 | 0.91 |
| share_error | rms_norm | partial | 27 | 0.14 | -0.19 | 0.44 |
| I_interaction | fvu | spearman | 27 | 0.93 | 0.81 | 0.97 |
| I_interaction | fvu | partial | 27 | 0.74 | 0.29 | 0.86 |
| I_interaction | tok_per_sent | spearman | 27 | 0.85 | 0.63 | 0.94 |
| I_interaction | tok_per_sent | partial | 27 | -0.57 | -0.71 | -0.04 |
| I_interaction | rms_norm | spearman | 27 | -0.89 | -0.96 | -0.74 |
| I_interaction | rms_norm | partial | 27 | 0.03 | -0.48 | 0.40 |

## INT6

Not analysed: fewer than 5 languages have a restoration share at INT6 (0 of 27; the source withholds the share when the gap's 95 % lower bound is <= 0.02). Raw table in `cross_language.csv`.

## What these CIs do not cover

- Language-cluster bootstrap over 27 languages only: it does not cover sentence sampling noise inside the 300 sentences per language (the shares' own CIs in `rescue.csv` are not propagated).
- One GPTQ seed / one quantized weight state per precision, one SAE (Gemma Scope 16k, layer 12), FLORES only, 300 sentences per language; languages are fixed, not drawn from a population.
- Correlation across 27 languages is not causal; languages differ simultaneously in script, fertility, residual norm and FVU, which is exactly what the VIF table measures.
- Tokens per sentence is mean `ntok` of the unedited items (max |mean ntok x 300 - fidelity rows| over languages = 3.64e-12); rms norm and FVU are the FP values from `fidelity.csv`.
- The hypothesis was formed after seeing rho of about 0.93 on these same files, so the CIs are descriptive, not confirmatory. Percentile bootstrap with few clusters is anti-conservative at the tails.
- Within-language (sentence-level) test needs per-sentence FVU from job J1 and is not run here.

## Provenance

- `/home/karma/Documents/ANLP/project/transfer_runs/func_inputs/analysis_gptq_rescue/fidelity.csv` sha256 `a924a2dd4a0144245d450cb01215dc1e7bdf1226ecc73ea4dfab088c82ba9a96`
- `/home/karma/Documents/ANLP/project/transfer_runs/func_inputs/analysis_gptq_rescue/rescue.csv` sha256 `5392e30b6f5ca8bd440879b694f59cd77b709906df505bb5dc29a1d1aece006e`
- `/home/karma/Documents/ANLP/project/transfer_runs/func_inputs/gptq_rescue/func_lm_eval_INT4.pt` sha256 `75eb2432fa4aad01ca9ada44c3e626ec9bd4bbef3f0e19da9dad8c8382472b94`
