# E1: what kind of amplification is the 4-bit GPTQ increase in excess harm?

Date: 2026-12-07. CPU only, from the saved per-sentence NLL item files. No paper file or `numbers.tex` was edited. Saved from the Opus analysis agent's report (condensed: the per-language table is omitted, see `gptq_int4/language_level.csv`; full CSVs in this folder). Numbers are the agent's; recompute with the commands at the end before quoting in the paper.

## Verdict

At 4 bits, removing a language's 64 features hurts that language slightly more than at full precision (median +0.022 nats/token), but "amplified 1.22x" is not robust enough to be the paper's headline:

1. **Additive-like, not multiplicative.** Log-log slope 0.90 [0.80, 0.97]. The 1.22 median ratio is carried by small-effect languages: for E_FP > 0.1 (19 of 27 languages) the median ratio is 1.09 [1.01, 1.26]; pooled ratio 1.11 [1.06, 1.20]; small-E_FP half 1.33.
2. **Not in every language.** Holm (with control-draw noise): 18 increase, 3 decrease (eng, por, sun), 6 no clear change.
3. **Baseline-normalised it shrinks to the edge of no change:** median ratio 1.16 [1.02, 1.27]; for E_FP > 0.1 it is 1.04 [0.97, 1.22] (CI includes 1).
4. **Missing variance:** one GPTQ artifact, one calibration draw, no matched weight-noise control. A 1.1-1.2x inflation under quantization is the range that failed to replicate in Bhandari & Wade (2609.06473).

**Robust:** persistence (lower CI bound of E_INT4 > 0 in 27/27 languages; smallest ratio 0.89), unchanged at 6 bits (median ratio 0.995 [0.978, 1.006]), a modest net positive 4-bit change (median dE +0.022 [+0.006, +0.069]), diffuse over sentences (about 66% of sentences up; not concentrated in high-loss sentences; not coupled to per-sentence quantization damage, median rho -0.05, null +-0.03).

**Recommended wording for C1:** "Ablating a language's 64 most selective features remains causal under GPTQ: its target-specific harm is unchanged at 6 bits (median ratio 1.00) and stays positive in all 27 languages at 4 bits. There it rises modestly (median +0.022 nats/token, 95% language-bootstrap CI [0.006, 0.069]; significant increases in 18 of 27 languages, decreases in 3). The rise is roughly additive, so ratios are largest where the full-precision effect is small (median ratio 1.22 overall, 1.09 for languages with a clear full-precision effect)." Drop "amplified 1.22x" as a stand-alone headline and drop the "leans harder" title. The current EACL title is consistent with these results.

**Gate:** if the 2 extra GPTQ calibration seeds do not reproduce median dE > 0 with a language-cluster CI excluding 0, demote to "preserved at 6 and 4 bits", no direction. If GPTQ-L2-matched Gaussian noise gives a similar dE, write "4-bit weight perturbation", not "GPTQ".

## Data and definitions

Inputs: `../transfer_runs/func_inputs/gptq_eval/func_lm_eval_{FP,INT4,INT6}.pt`, `legacy_eval/...INT4.pt`, `rtnm_eval/...INT4.pt` (FP files of the three arms are bit-identical). 27 FLORES languages x 300 aligned sentences, K64 group, 3 activity-matched control draws. Excess harm E per sentence = NLL(zero K64) - mean over 3 control draws of NLL(zero control); per language E = sum over sentences / sum of tokens (reproduces archived `effects_by_language.csv` to 1e-16). ratio = E_INT4/E_FP; dE = E_INT4 - E_FP; nE = E/L (L = unedited baseline loss at the same precision); gap share = dE/(L_INT4 - L_FP). Intervals: paired sentence bootstrap (10,000) widened by control-draw SE; language-cluster bootstrap for across-language aggregates; Holm over 27 tests.

## 1. Language level, GPTQ INT4 vs FP (95% CIs)

| statistic | point | language-cluster CI | sentence CI |
|---|---|---|---|
| median ratio E_INT4/E_FP | 1.223 | [1.064, 1.334] | [1.140, 1.236] |
| median dE (nats/token) | +0.0224 | [+0.0063, +0.0693] | [+0.0192, +0.0306] |
| mean dE | +0.0756 | [+0.0297, +0.1305] | [+0.0702, +0.0811] |
| languages with dE > 0 | 23/27 | [19, 26] | [20, 23] |
| median nE ratio | 1.161 | [1.020, 1.268] | [1.100, 1.183] |
| median dnE | +0.0082 | [+0.0007, +0.0161] | [+0.0063, +0.0093] |
| median gap share | 0.19 | [0.05, 0.47] | [0.17, 0.24] |
| pooled ratio | 1.107 | [1.061, 1.197] | |
| median ratio, E_FP > 0.1 (n=19) | 1.088 | [1.010, 1.261] | |
| median nE ratio, E_FP > 0.1 | 1.039 | [0.971, 1.218] | |
| median ratio small-E_FP half (13) / large half (14) | 1.334 / 1.100 | [1.088, 1.567] / [1.006, 1.261] | |

Leave-one-language-out: median ratio 1.187-1.225, median dE 0.0209-0.0256. Single control draws: median ratios 1.221 / 1.198 / 1.227.

Counts (27 languages): dE point > 0: 23; CI excludes 0 positive: 19; Holm increase 18, Holm decrease 3 (eng, por, sun); normalised dnE Holm: 15 up, 3 down. In 7 languages dE exceeds the whole quantization loss gap (kor, ukr, spa, amh, yor, lao, zho), so the increase is not a slice of general damage.

## 2. Additive vs multiplicative; noisy-denominator check

- OLS slope 1.073 [1.007, 1.135], intercept +0.024 [-0.008, +0.059]. Theil-Sen 1.074 [0.960, 1.180]. Log-log slope 0.905 [0.798, 0.969]. Additive (+0.022) fit has median |log error| 0.161 vs 0.183 for multiplicative (x1.22); CIs overlap.
- rho(ratio, E_FP) = -0.50 [-0.73, -0.13] is NOT a noisy-denominator artifact: multiplicative+noise null p = 0.012; constant-additive null rejected (p = 0.0005); heterogeneous additive null consistent (p = 0.42); heterogeneous multiplicative borderline rejected (p = 0.050). Split halves: -0.49 (range -0.57 to -0.40), cross-half log-log slope 0.90.
- Reading: a language-specific added amount that barely scales with the FP effect size (rho(dE, E_FP) = +0.28 [-0.20, +0.71]); e.g. vie +0.029 nats gives ratio 3.45.

## 3. Sentence level

65.8% of the 8,100 sentence-language pairs increase (per-language median 69.3%; >50% in 22/27 languages). Top 10% of sentences by FP loss supply 5.7% of the net increase vs 6.9% of tokens. Median within-language rho(delta excess, delta baseline loss) = -0.048 (null +-0.028): the proposal's prediction (ii) (positive coupling, rho >= 0.15) is falsified. Dropping the 5% most extreme sentences leaves median dE at +0.017, positive in 24/27 languages. Token-level composition (stage 3, GPU) not run.

## 4. Other arms (same FP data)

| arm | median ratio [CI] | median dE [CI] | ratio E_FP>0.1 | median nE ratio | Holm up/down | log-log slope | sentences up |
|---|---|---|---|---|---|---|---|
| GPTQ INT6 | 0.995 [0.978, 1.006] | -0.002 [-0.005, +0.001] | 0.99 | 0.995 | 1 / 9 | 0.99 | 45.9% |
| GPTQ INT4 | 1.223 [1.064, 1.334] | +0.022 [+0.006, +0.069] | 1.09 | 1.161 | 18 / 3 | 0.90 | 65.8% |
| matched RTN INT4 | 1.355 [1.170, 1.978] | +0.076 [+0.031, +0.133] | 1.20 | 1.230 | 21 / 3 | 0.81 | 71.4% |
| legacy RTN INT4 | 1.538 [1.281, 2.629] | +0.139 [+0.056, +0.210] | 1.38 | 1.308 | 23 / 1 | 0.79 | 77.0% |

The increase grows with how much the quantizer damages the model. Only legacy RTN shows a weak positive sentence-level coupling to damage.

## 5. Not covered by these CIs

Quantizer variance (one GPTQ artifact, one calibration sample); perturbation specificity (no matched-L2 Gaussian noise yet); control-feature sampling with only 3 draws (included in per-language CIs, not in language-cluster aggregates); test-set reuse (same FLORES sentences as feature selection, exploratory); token-level composition (not run).

## Proposed macro values (not written to numbers.tex)

`\ratioGptq` 1.22 [1.06, 1.33] (never alone); `\dEGptq` 0.022 [0.006, 0.069] nats/token (suggested headline); `\nUpGptq`/`\nDownGptq`/`\nFlatGptq` 18/3/6; `\nPosGptq` 23; `\nratioGptq` 1.16 [1.02, 1.27]; `\dnEGptq` 0.008 [0.0007, 0.016]; `\ratioGptqClearFp` 1.09 [1.01, 1.26]; `\nratioGptqClearFp` 1.04 [0.97, 1.22]; `\pooledRatioGptq` 1.11 [1.06, 1.20]; `\gapShareGptq` 0.19 [0.05, 0.47]; `\loglogSlopeGptq` 0.90 [0.80, 0.97]; `\rhoRatioEfpGptq` -0.50; `\sentUpGptq` 66%; `\rhoDamageGptq` -0.05; `\ratioGptqSix` 1.00 [0.98, 1.01]; `\dEGptqSix` -0.002 [-0.005, +0.001]; `\ratioMatched` recomputed 1.355 [1.17, 1.98]; `\ratioLegacy` recomputed 1.538 [1.28, 2.63].

## Reproduce

```
python scripts/g0/srw/run_e1_amplification.py
python scripts/g0/srw/run_e1_amplification.py --quant gptq_eval/func_lm_eval_INT6.pt --tag gptq_int6
python scripts/g0/srw/run_e1_amplification.py --quant rtnm_eval/func_lm_eval_INT4.pt --tag rtnm_int4 --archive analysis_rtnm_eval/effects_by_language.csv
python scripts/g0/srw/run_e1_amplification.py --quant legacy_eval/func_lm_eval_INT4.pt --tag legacy_int4 --archive $PWD/reports/functional_validation/results/eval/effects_by_language.csv
python scripts/g0/srw/summarize_e1.py
```
Code: `scripts/g0/srw/e1_amplification.py`, `run_e1_amplification.py`, `summarize_e1.py`; tests `scripts/g0/tests/test_srw_e1_amplification.py` (21 pass).
