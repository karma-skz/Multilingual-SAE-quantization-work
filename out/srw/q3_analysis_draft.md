# Q3 analysis draft (job 120404, `srw-q3-full-20261208`): output-language check of K64 ablation, FP and GPTQ INT4

Draft written by a Sonnet subagent, 2026-12-08. Numbers are copied from the files named in each line (all under `out/srw/q3_analysis/` unless another path is given; local mirror of the Ada job in `transfer_runs/srw-q3-full-120404`). No Opus verdict yet: sentences marked "reading" are the drafter's reading and need the analyst's check. No paper file was edited.

## 0. Verdict (first)

1. **The pre-registered fallback explanation is NOT supported** (`analysis/decision.json`: `outcome = not_supported`; holds P3.1 true, P3.2 false, P3.3 false). The rule needs P3.2 (the INT4 change of the baseline non-target share is larger for D3 = eng/por/sun than for the 18 U18 languages) to hold. It does not: d = -0.011, 95% CI [-0.046, 0.022], Holm p = 1.0. The outcome is the same in all four pre-stated sensitivity variants (primary, confident-only, degenerate removed, gold-filtered).
2. P3.1 holds (D3 minus U18 ablation-induced non-target excess at FP = +0.213, CI [0.164, 0.263], Holm p = 0.003), but the reading is that this difference is not a language-switching effect for the group as a whole: it is carried by por (0.82, almost all Spanish) and eng (0.28, which is degenerate text, not another language: 24 of 100 zero_K64 continuations are degenerate and only 1 is a sibling); sun contributes 0.09 and is not Holm-positive (p_Holm 0.30), and sun has the weakest language ID in the roster (gold accuracy 0.77).
3. P3.3 does not hold: Spearman(dE from E1, dB) = -0.128, CI [-0.487, 0.291] (pre-stated threshold <= -0.4; the CI includes zero).
4. Validity of loss-based harm (the "secondary" purpose): the pre-stated behavioural-effect rule (FP effect positive after Holm in >= 20/27 languages) is **not met: 13/27**. 10 languages exceed the flag value X^FP > 0.2. Spearman(X^FP, E^FP) = 0.869 (exploratory; both are large for the same languages). The paper may say that K64 ablation changes the generated text for a subset of languages; it may not say "switches the output language in n/27" without separating language switch from degeneration (section 3).
5. The section-9 draw-0 sensitivity analyses (exploratory, pre-declared) do not change anything: English dE -0.0187 -> -0.0162 with draw 0 only and still excludes 0 (the English harm drop is not a control-draw artifact by the rule fixed in the spec); the exploratory Spearman of dE against the whole-residual restoration share and against the loss gap are about 0 (rho 0.004 and -0.006).
6. Net for the paper: the "language-confusion fallback" mechanism for the eng/por/sun harm drop is not supported by this experiment; the harm drop stays a reproducible heterogeneity without a demonstrated mechanism (the spec's "not supported" branch: appendix or discussion only). This experiment does not rule out other mechanisms and measures free generation of 32 tokens under greedy decoding on 100 prompts per language, not the teacher-forced loss that E1 uses.

## 1. Frozen rules and what happened (pre-registered)

Rules and thresholds are frozen in `scripts/g0/srw/q3_analysis.py` (`RULES`, hash `962c8a66c11eb67afa01fbc6679a53f7e9ba22d5a4ec053414b3c975fb8ff350`, written into `analysis/decision.json` and `sensitivity_draw0.json`); the spec is section 5.1 of `docs/superpowers/plans/2026-12-08-q1-q2-q3-experiment-specs.md`. Holm family H-Q3 = {P3.1, P3.2, P3.3}, alpha 0.05, B = 2000, seed 3, prompt-id cluster bootstrap for P3.1 and P3.2, language bootstrap for P3.3. Source of the numbers: `analysis/contrasts.csv`, `analysis/decision.json`.

| Prediction (pre-stated) | Estimate | 95% CI | p | p Holm | Outcome |
|---|---|---|---|---|---|
| P3.1: mean_D3 X^FP - mean_U18 X^FP > 0 | +0.2128 | [0.1635, 0.2632] | 0.0010 | 0.0030 | holds (sign and Holm) |
| P3.2: mean_D3 dB - mean_U18 dB > 0 | -0.0111 | [-0.0456, 0.0222] | 0.543 | 1.0 | does not hold (wrong sign, CI includes 0) |
| P3.3: Spearman(dE, dB) <= -0.4 (27 languages) | -0.1279 | [-0.4869, 0.2906] | 0.925 (one-sided against rho > -0.4) | 1.0 | does not hold |

D3 = {eng_Latn, por_Latn, sun_Latn}; U18 = the 18 languages that are neither D3 nor in the flat set (`scripts/g0/srw/prereg/q3_sets.json`). Group means (from `analysis/validity.csv`): X^FP D3 0.398 vs U18 0.185; dB D3 0.003 vs U18 0.014. Per-language dB for D3: eng +0.02 [0.00, 0.05], por +0.03 [0.00, 0.07], sun -0.04 [-0.14, 0.06].

| Pre-stated item | Result | Source |
|---|---|---|
| RULE decision "fallback supported if P3.2 holds AND (P3.1 or P3.3)" | P3.2 false -> `not_supported` ("fallback_supported_not_eng" relabel not reachable) | `decision.json` |
| Sensitivity: confident non-targets only | not_supported (P3.1 true, P3.2 false, P3.3 false) | `sensitivity.csv` |
| Sensitivity: degenerate texts not counted | not_supported (same pattern) | `sensitivity.csv` |
| Sensitivity: gold accuracy < 0.9 dropped (amh_Ethi, lao_Laoo, sun_Latn excluded) | not_supported (same pattern) | `sensitivity.csv` |
| pol (D4), descriptive repeats | P3.1 +0.160 [0.117, 0.204]; P3.2 -0.0094 [-0.0378, 0.0172] | `contrasts.csv` rows D4_* |
| Behavioural-effect rule (X^FP positive after Holm in >= 20/27) | NOT met: 13/27 | `decision.json` validity, `validity.csv` |
| Flag X^FP > 0.2 | eng, por, spa, zho_Hans, kor, amh, lao, deu, fra, ibo (10 languages); pol 0.187 and yor 0.173 just below | `validity.csv` |
| Spearman(X^FP, E^FP) (reported, no causal claim) | 0.869 | `decision.json` |
| "shows" flags (lower bound of X^FP or dB above 0): relevant only for the relabel | eng, por, sun all true (X^FP lower bounds 0.19, 0.74, 0.01) | `decision.json` |
| Gates (G-ART, G-STATE-FP/INT4, G-HOOK, G-SPLIT, G-SHAM, G-RERUN, G-STATES-DIFFER) | all 10 true | `job_meta/srw-q3-full-120404/gates.json` |
| LID gold-calibration gate (>= 0.9 per language; 12-token gold texts) | 24/27 languages pass; sun 0.77, amh 0.64, lao 0.88 flagged | `gold_calibration.csv`, `meta_lid.json` |

Per-language X^FP and dB with intervals: `analysis/validity.csv`; non-target shares by state and condition: `analysis/switch_by_language.csv`; sibling shares for the 10 languages with sibling sets: `analysis/sibling_shares.csv` (por: Spanish share 0.73 at FP and 0.66 at INT4 under zero_K64 vs 0.00 for none and controls).

## 2. Setup actually used and deviations from the pre-registration

- Generation: job 120404, snapshot `repo_srw_20261208e`, GPTQ INT4 artifact hash equal to the frozen one (G-ART), 100 frozen prompts x 27 languages x 5 conditions x 2 states = 27,000 continuations (13,500 per state), 32 new tokens greedy. Prompt length 16 + 12 gold tokens (decision of 2026-12-08, recorded in the spec before any Q3 data).
- LID stage (new, 2026-12-08): GlotLID v3 `cis-lmu/glotlid` `model.bin`, 782,808,607 bytes, sha256 `3b26297652e105cb63acde0fbf5aa228161528b519331e58a7c94ea9fe58474c` (equals the HF LFS sha256), 2060 labels. Run as SLURM job 121330 (CPU, partition u22 without GPU, 1 min 10 s) because the Ada login node has a 2 GB memory cgroup and killed the first attempt.
- Label map: the frozen prereg file was NOT edited (hashes unchanged, equal to those in `meta_q3.json`). All 26 identity labels and all sibling/comparator labels exist in the model (`label_check.json`: `problems: []`, `sibling_labels_missing: {}`). For zho_Hans (null in the prereg file) the script rule written before the model was opened picks the first present candidate of (cmn_Hani, cmn_Hans, zho_Hans): only `cmn_Hani` exists, so zho_Hans -> `cmn_Hani` (`label_overrides.json`, passed with `--label-overrides`; `meta_lid.json` records `label_doc_verified: false` because the prereg file still says unverified; the verification record is `label_check.json` plus `label_overrides.json`). The Chinese-like model labels are cmn_Hani, hak_Hani, hak_Latn, lzh_Hani, nan_Latn, wuu_Hani, yue_Hani, zho_Bopo; no Simplified/Traditional split exists in this model. In the gold texts 4 zho_Hans items were classified as another Hani label and 4 as low confidence (accuracy 0.92).
- Decode check: `decode(gen_token_ids, skip_special_tokens=False) == gen_text` on all 27,000 rows (0 mismatches; `decode_check.json`; tokenizer snapshot `c5ebcd40d208330abc697524c919956e692655cf`).
- The spec for the analysis snapshot `repo_srw_20261208f` includes section 9 (added after the job), so `meta_lid.json` records spec hash `2126436a...` while the generation job recorded `a78b6f0d...` (the pre-section-9 hash, see the Q1 report provenance).
- One code correction before any section-9 number was reported: `q3_sensitivity.py` computed "clean control draws" over all 5 manifest draws, but E1 and Q3 evaluated only ctrl0-ctrl2; the first run crashed (index error), the script was changed to restrict to draws 0-2 (`N_DRAWS_USED = 3`; 4 unit tests pass). Consequence: clean draws are eng [0] (the same as draw 0 only) and jpn [0, 1]. Draw 3 (also clean for English) was never evaluated.

## 3. Exploratory reading (not pre-registered; labelled as such in any text)

What the non-target excess consists of (counts of 100 FP zero_K64 continuations, from `lid_labels.jsonl`; descriptive, not tested):

| language | target | main non-target content |
|---|---|---|
| por | 15 | 73 Spanish (sibling), 7 low confidence, 3 degenerate |
| eng | 72 | 24 degenerate, 3 low confidence, 1 sibling (no switch to another language) |
| spa | 73 | 20 English, 4 French (other same script) |
| zho_Hans | 0 (cmn_Hani) | 89 English (other script) |
| kor | 60 | 30 Japanese, 6 degenerate |
| deu | 44 | 22 English, 11 French, 10 Spanish, 12 low confidence |
| lao | 17 | 24 Thai, 14 English, 31 degenerate |
| fra | 61 | 23 degenerate, 9 low confidence, 7 other Latin |
| ibo | 42 | 46 degenerate, 10 low confidence |
| pol (below flag) | 81 | 15 Russian |
| amh | 4 | 69 too short (also 31 of 100 gold texts), 14 degenerate |

Reading: ablating a K64 group does move generation to another language for several languages (por -> Spanish, zho -> English, kor -> Japanese, pol -> Russian, deu -> English), (whether this matches published language-specific-feature ablation results is not checked here); for eng, fra and ibo it mostly produces degenerate text instead. "Output-language switch" and "degeneration" are different behaviours and the categories keep them apart; the primary measure N (everything not target) counts both, and P3.1 holds under the confident-only and degenerate-removed variants as well (`sensitivity.csv`).

sun is a poor test case for the D3 hypothesis: GlotLID agrees with the gold label for only 77% of the 12-token gold texts (19 low confidence, 4 Indonesian), and 63% of the FP `none` continuations are scored non-target (26 sibling labels, mostly Indonesian, 21 degenerate, 13 low confidence, 3 other same script), so a baseline-confusion change (dB) is measured against a very noisy baseline.

## 4. Section-9 sensitivity analyses (pre-declared exploratory; `analysis/sensitivity_draw0.json`, `e1_draw0_by_language.csv`, `q3_draw0_by_language.csv`; script `scripts/g0/srw/q3_sensitivity.py`, run locally with E1 inputs `transfer_runs/func_inputs/gptq_eval/func_lm_eval_{FP,INT4}.pt`; not in the Holm family, not part of the frozen rules)

(a) E1 draw-0-only dE (paired sentence bootstrap, B = 10,000, seed 0 as E1; sentences share positions between states):

| language | dE, 3 draws [CI] | dE, draw 0 only [CI], p |
|---|---|---|
| eng | -0.0187 [-0.0269, -0.0109] | -0.0162 [-0.0245, -0.0082], p = 0.0004 |
| por | -0.0815 [-0.1205, -0.0421] | -0.0797 [-0.1187, -0.0401] |
| sun | -0.0909 [-0.1135, -0.0693] | -0.0922 [-0.1147, -0.0706] |
| pol | -0.0211 [-0.0535, 0.0090] | -0.0212 [-0.0538, 0.0090] (still includes 0) |
| jpn | +0.0721 [0.0606, 0.0840] | +0.0738 [0.0621, 0.0857]; clean draws {0, 1}: +0.0714 [0.0599, 0.0832] |

Pre-declared interpretation rule (spec 9.2): "if English's INT4 harm drop disappears with draw 0 only, treat it as a control artifact". It does not disappear (dE stays negative with a CI that excludes 0), so the English result is not treated as a control artifact. **Caveat that stays:** draw 0 is clean of the flagged dense features (1041, 6810, 4667, 1178), but the English K64 group itself contains feature 1041 (`flagged.eng_Latn.group = [1041]`), i.e. English `zero_K64` ablates 1041 in every comparison; replacing the controls cannot remove that. The optional GPU test (English NLL with and without 1041) was not run, so whether 1041 contributes to the English harm drop (or to the 24 degenerate English FP continuations) is open. The draw-0 numbers also leave the E1 ordering unchanged (most negative dE: sun, por, pol, eng).

(b) Q3 switch measure with controls restricted to draw 0 (prompt-id bootstrap): P3.1 contrast FP +0.2144 [0.1639, 0.2678] (3 draws: +0.2128), INT4 +0.1456 [0.0900, 0.2000] (3 draws: +0.1483); English X^FP is 0.28 with either (all English FP control continuations are target in draws 0-2, so the control draw does not change X^FP; INT4 0.26 vs 0.253); Japanese X^FP 0.11 (3 draws 0.093). With clean-draws-only controls (eng [0]; jpn [0, 1]) the P3.1 contrast is +0.2144 (eng set) and +0.2144 (jpn set) at FP and +0.1456 / +0.1436 at INT4 (`sensitivity_draw0.json` q3.clean_eng, q3.clean_jpn). No result of the main decision changes.

(c) Exploratory Spearman of E1 dE (27 languages, language bootstrap B = 2000, seed 3) against the Q2 whole-residual restoration share (`rescue_full`) and against the per-language loss gap: 3-draw dE vs share rho = 0.004 [-0.428, 0.393]; vs gap rho = -0.006 [-0.424, 0.440]; draw-0 dE vs share 0.010 [-0.435, 0.416]; vs gap -0.010 [-0.430, 0.437]. Reading: no detectable relation between the INT4 excess-harm change and how much of a language's loss gap the whole layer-12 residual restores, with CIs too wide to rule out moderate correlations of either sign. This does not test "damage lives downstream of layer 12" in any decisive way.

## 5. What these results do not cover

- 100 prompts per language, 32 greedy tokens, GlotLID on short texts; dB intervals are about +-0.03-0.07, so a small true D3 confusion increase is not excluded; the gold-accuracy gate failed for sun, amh, lao.
- Teacher-forced loss (E1) and free generation are different behaviours (confound 9 of the spec); P3.3 compares a loss statistic with a generation statistic.
- The D3/U18 sets were fixed from the E1 data that motivated the question (confound 8): the P3.x family is exploratory about mechanism by construction.
- One SAE layer (12), one model, FLORES prompts only; INT6 was not generated.
- Chinese: zho_Hans is scored against cmn_Hani; the model has no separate Simplified label, and Wu/Cantonese/Hakka labels count as "other same script".
- Sibling sets were fixed in advance (`q3_siblings.json`); languages outside them can only fall into "other same script", so sibling shares are undefined for most languages.

## 6. Provenance (sha256 prefixes full where short list is useful; complete per-file list = HF manifest, `out/srw/job_meta/srw-q3-full-120404/HF_MANIFEST.sha256`)

- Generation: SLURM 120404 (`srw-q3-full`), COMPLETED 7:41:14, snapshot `repo_srw_20261208e`; wandb run `ea59499e` (synced from the Ada login node, project `anlp-project`). gen_FP.jsonl `a59bd6a9...`, gen_INT4.jsonl `2bbc4326...`, prompts_q3.json `f1da3d79...` (equals `scripts/g0/srw/prereg/prompts_q3.json`).
- LID + analysis: snapshot `repo_srw_20261208f` (`scripts/g0/srw_ada/q3_check_labels.py`, `q3_check_decode.py`, `q3_lid_chain.sh`, `q3_lid_cpu.sbatch`, `q3_wandb_log.py`; entry `python -I scripts/g0/srw/q3_run.py ... --stages lid` then `--stages analysis`, in `/home2/karma/duan-verify/lidenv`: numpy 1.26.4, fasttext-wheel 0.9.2, main-env site-packages appended); SLURM 121330 (CPU); wandb offline runs `rlp35bu4` (lid + analysis) and `n12nbrby` (sensitivity files), both synced. lid_labels.jsonl `1441de8e...`, decision.json `b29e9b13...`, contrasts.csv `e698c50b...`, validity.csv `5fcc3920...`, gold_calibration.csv `fccda481...`, sensitivity_draw0.json `6ecf386f...`, label_overrides.json (see manifest), GlotLID model `3b262976...`.
- Local copy: `/home/karma/Documents/ANLP/project/transfer_runs/srw-q3-full-120404` (all new files sha256-verified against Ada); small metadata and tables mirrored in `out/srw/job_meta/srw-q3-full-120404/` and `out/srw/q3_analysis/`.
- HF archive: dataset repo `karma-skz/always-late-artifacts`, prefix `srw/q3_full_120404/`, commit `6234334897f0a3da0b27ae39ec39d3e5d7868854`, 27 files 27.8 MB, `verify` ok, per-upload manifest `srw/q3_full_120404/MANIFEST.sha256` sha256 `63cd26748795b3ceb6c217908142963591bbd718850837acccbaf5ac809bf592`; spec `reports/g0/hf_spec_srw_q3_full.json` (gen_parts/ not uploaded: they are the split of gen_*.jsonl). The section-9 files were computed on the laptop (E1 `.pt` inputs are local) with the corrected script, copied to the Ada analysis dir (sha256 checked) and uploaded with the rest; they were logged to wandb as run `n12nbrby` (hashes only).
- Outside papers: no HF or wandb names go into any paper (anonymity rule).
