# Central question, claim status and experiment plan (supersedes the experiment parts of 2026-12-05-srw-paper-strengthening.md)

Written 2026-12-07. Targets: NAACL 2027 SRW (deadline 11 Jan 2027) is the MAIN target; EACL 2027 SRW (deadline 15 Dec 2026, submit by 14 Dec) only if the paper is realistically acceptable by ~12 Dec; one SRW only, so an EACL acceptance (reviews ~5 Jan) cancels the NAACL submission. Log of what happens: `progress.md`. Rules for agents: `instructions.md`.

## 1. Where the paper stands (after the novelty audit and E1)

Sources: `reports/SAE quantization paper novelty audit.md`, `reports/srw_new_experiment_proposals.md`, `out/srw/e1_amplification/report.md`, `research_notes/SAE quantization open questions/*.md`.

| claim | status in the literature / our data | how the paper treats it |
|---|---|---|
| Group ablation of 64 language features harms the language, 27/27, matched controls, dose-response, 9B | Already shown on Gemma-2 + Gemma Scope (Deng 2505.05111, Andrylie 2507.11230; Verma 2604.05090 has Gemma-2-2B causal results in its Appendix G.5, check its controls claim; Chou 2507.13410) | replication/precondition with citations; never "first"; new only in breadth (27 languages, 64-feature groups, dose over group size, GPTQ) |
| Effect persists at 4-bit GPTQ, unchanged at 6-bit | New (no SAE/language-feature ablation on GPTQ found). E1: median ratio 1.22 [1.06, 1.33], but additive-like (log-log slope 0.90); median dE +0.022 nats/token [0.006, 0.069]; 18/27 up, 3 down (eng, por, sun), 6 flat; for E_FP>0.1 ratio 1.09, baseline-normalised 1.04 [0.97, 1.22] | headline = persistence + modest roughly additive rise; NOT "amplified 1.22x". Gate: +2 GPTQ calibration seeds must reproduce dE>0; matched-L2 Gaussian weight noise decides "GPTQ" vs "4-bit perturbation" wording |
| Restoration at layer 12 | New at feature level. GPTQ INT4: language group 2.0%, all SAE features 10.8%, error term alone -4.4% [-5.6,-3.3], whole residual 41.4% (`analysis_gptq_rescue/report.md`) | state NON-ADDITIVE (error term alone hurts); the old sentence "most restorable damage sits in the SAE error term" was wrong and is removed from both drafts |
| Output-language switching | Established (Chou, Deng); Verma notes switching makes perplexity look better | validity/mechanism check only (language-ID of generations), not a contribution |
| Belebele null | Expected (Andrylie A.11, Mondal 2503.17456) | one sentence |
| Survival vs function (same-yardstick) | GPTQ INT4 drift read 27.0 vs write 29.2 floor units (comparable); INT6 read 5.0 vs write 2.9. The old "13% vs 99.7%" dissociation does not hold | appendix; no "read more than write" claim |
| Identity retrieval ~100% | probably trivial (any distinct directions) | appendix only, with nulls; cut from main text |
| BOS correction of Duan 2606.03002 | Ingredients documented (Gemma Scope, Owen 2503.22329); correction itself new. ALREADY DONE as job R2: Duan's own code on identical windows, only BOS changed: ppl 458.4 -> 16.1, 6-bit survival 51.15% -> 97.52% (`reports/audit_our_vs_duan.md`). Do NOT rerun | keep as contribution 3; manual: contact Duan before submission |

Dropped: RTN-vs-GPTQ comparison (user decision: GPTQ is the only quantizer in the main text; RTN only in a short appendix "Earlier RTN Experiments"), quantized 9B (does not fit 11 GB), AWQ, Belebele extensions.

## 2. Central question: the three directions (Questions 1, 2, 3)

The user wants one smaller but more important problem answered as a byproduct, even if it goes beyond language features. Four researchers searched (notes in `research_notes/SAE quantization open questions/`: `interp_under_compression.md`, `multilingual_quantization_open_questions.md`, `byproduct_methodology_problems.md`, `our_data_candidates.md`). The three directions below are the ones the user asked to carry forward. Question 1 is RECOMMENDED as the paper's central question (pending the user's confirmation); Questions 2 and 3 share its Ada jobs and can be secondary sections or appendix material.

### Question 1: Can a sparse autoencoder localize weight-quantization damage at all?

**Findings so far (our own data).**
- Restoration is non-additive under every quantizer. Share of the 4-bit loss gap recovered by restoring (all SAE features / error term alone / whole residual): GPTQ INT4 10.8 / -4.4 / 41.4%; matched RTN INT4 13.7 / -2.4 / 35.2%; legacy INT4 17.4 / 1.1 / 39.3%; legacy INT5 -0.2 / -6.2 / 29.7%. GPTQ error-term-alone interval [-5.6, -3.3] (`../transfer_runs/func_inputs/analysis_gptq_rescue/report.md`, also tables A12/A13 in `reports/PROJECT_RESULTS.md`).
- Restoring features and error term together beats the sum of the parts in 67-100% of sentences per language, so it is not driven by outliers.
- Read/write drift (same-yardstick) agrees: at 6 bits reads drift about 1.7x more than writes in every quantizer.
- Literature gap: Duan 2606.03002 (names causal validation as next step), Borobia 2603.25325 (survival does not predict causal importance under pruning), Bhandari & Wade 2609.06473, Chang 2506.12044 all leave "does feature-level damage matter causally" open; methodology calls (Korznikov 2602.14111, Chanin 2605.18229, Delisle & Tan 2611.13548, Makelov 2311.17030) ask for sanity checks and random baselines. No paper tests SAE-feature restoration in a quantized model.

**Work required.**
1. Per-token geometry at layer 12 (about 0.5 GPU-h): norms and angle between the change in the feature-code reconstruction, the change in the residual, and the change in the error term; split the feature change into on/off flips and amplitude changes.
2. New restoration variants (about 3 GPU-h plus 1-1.5 days of code): amplitude-only, flip-only, projection onto the span of the active features' decoder directions, a random-subspace control; add residual restoration at layers about 6 and 18.
3. CPU: per-language relation to the SAE's fraction of variance unexplained, controlling for tokens per sentence and residual norm.
4. Hypothesis under test: JumpReLU codes overreact to small weight perturbations and the error term cancels part of it.

**Caveats and falsifiers.**
- The cancellation numbers are UNVERIFIED approximations from averaged per-token norms: at GPTQ INT6 the feature code moves 1.27x as much as the residual it encodes, implied angle -0.73, and the cancellation grows as the perturbation shrinks (-0.28 at legacy INT4 to -0.73 at GPTQ INT6). They need the per-token check (job B).
- Per-language benefit of restoring both parts tracks the SAE's fraction of variance unexplained (rho +0.93), but that measure is collinear with tokens per sentence and residual norm (|rho| >= 0.97): we cannot say which drives it. For lao, khm and amh restoring all SAE features makes the 4-bit model worse (lao -15%).
- If the per-token angle is near zero, the effect comes from downstream nonlinearity, which is less interesting. If projection onto the dictionary span also recovers only about 11%, damage sits outside the dictionary: still a result.
- One SAE per layer, so no SAE-seed control; one layer (12) unless the layer sweep fits; main risk is engineering time (3 days).
- The earlier draft sentence "most restorable damage sits in the SAE error term" was wrong (error term alone is -4.4%) and has been removed from both drafts.

### Question 2: Is the restorable damage language-specific and low-rank, but not aligned with the language features?

**STATUS: CLOSED, NULL/NEGATIVE (2026-12-08). Do not rerun.** Full run job 120403 (27 languages, GPTQ INT4, layer 12, fit on FLORES dev, evaluate on devtest). Source of truth: `out/srw/q2_lowrank/report.md` (+ CSV/JSON beside it) and `reports/srw_smoke_q2_20261208.md`. Written into both papers (NAACL main text + appendix `app:q2`; EACL one sentence + appendix `app:q2`; macros `\qTwo*` in `paper/srw/shared/numbers.tex`).
- C2.1 NOT supported: language conditioning adds d1 = 0.0152 [0.0129, 0.0173] at rank 2 over a global correction, below the pre-registered margin 0.03 (small positive gain exists; never write "no language structure").
- C2.2 NOT supported: rank-8 per-language oracle recovers 0.0872 vs 0.4136 for the whole FP residual (high-dimensional, token-specific damage).
- C2.3 NOT aligned: K64 decoder span 0.0800 vs 0.0647 for activity-matched control spans (d3 = 0.0153 [0.0110, 0.0194]); language features are not special carriers. 2 of 8 pre-stated predictions held.
- Best deployable repair: per-language ridge from the quantized residual 0.1459 (global 0.1159); constant mean shift 0.0253 / 0.0341; oracle rank-64 per language 0.1881.
- Caveats: layer 12, one SAE/model/GPTQ artifact, FLORES only, static subspaces, global comparator is an equal-weight mixture, no ulp-jitter floor, eng control-span overlap unexplained, INT6 not run.


**Findings so far.**
- Per-language restoration of the language group tracks how far that language's own feature code moved under quantization (rho 0.70; yor 12%, sun 10%).
- Whole-residual restoration ranges from 25% (por) to 57% (tam) across languages.
- Closest prior work: Language-Conditional Dequantization (arXiv 2608.11786, GPTQ INT3 on Qwen2.5-3B and Llama-3.2-3B): per-language rank-2 corrections recover 70-83% of the non-Latin perplexity gap but only 17-28% of the GlobalMMLU gap; for Arabic and Japanese the correction subspace is effectively one-dimensional. AxBench (2501.17148) and 2604.16697 find SAE features are a weak lever for interventions, which makes a null for language features look expected.

**Work required.** Proposal E3 in `reports/srw_new_experiment_proposals.md`: at layer 12, fit global and per-language mean shifts and rank-k linear corrections on held-out calibration text, compare their recovery with restoring the language features (2%) and the whole residual (41%). About 2.5 GPU-h plus 1-2 days of code; can share the job of Question 1.

**Caveats.** The 2608.11786 result was seen at abstract level only and uses different models and 3 bits; fitted corrections must be evaluated on held-out sentences to avoid overfitting; a language-specific low-rank repair that works would show the damage is language-specific but would say little about the SAE features; null risk moderate. Fits the NAACL long version better than the 4-page EACL paper.

### Question 3: Why does 4-bit ablation harm drop for English, Portuguese and Sundanese (and Polish)?

**Findings so far.**
- E1 (`out/srw/e1_amplification/report.md`): at GPTQ INT4 three languages show a Holm-significant DEcrease in excess harm (eng, por, sun); pol decreases but not significantly; 18 of 27 increase, 6 flat.
- The decrease comes from the group's own harm falling, not from control harm rising. The per-language pattern reproduces across quantizers on disjoint sentence halves (rho 0.77 against matched RTN, 0.62 against legacy).
- Not explained by group activation shrinkage, the loss gap, or tokens per sentence. Calibration coverage is ruled out because matched RTN, which has no calibration, shows the same pattern. There is a Latin-script tilt (p = 0.008 on log-ratio) but it is confounded.

**Work required.** Hypothesis: ablation makes the model fall back to a sibling language, so loss on the target text does not rise as expected (Verma 2604.05090 reports that language switching makes perplexity look better; check its Appendix G.5 on Gemma-2-2B). Test inside the output-language job (experiment F): language-ID (GlotLID) of greedy continuations after K64 removal at FP and INT4 for these four languages plus controls. About 1-2 GPU-h on top of F. Pre-state the rule before looking.

**Caveats.** High null risk; the explanation may be unknowable at this sample size (27 languages, collinear predictors); the Verma link is unverified for our setting; results would belong in the appendix or discussion unless the fallback is confirmed. It also doubles as the validity check for loss-based harm (Question D in the methodology list: is loss a valid importance measure when ablation switches output language).

### Other candidates (not chosen)
BOS position is never restored in our patches (41% may understate; about 1-1.5 GPU-h, likely small); depth sweep of restorable damage (mostly replicates Chang 2506.12044 unless run inside Question 1); fertility / script / zho 7.6 vs ben 0.01 (weak, appendix); methodology alternatives: token-position (BOS) contamination of SAE conclusions, matched controls and noise floors for feature-ablation claims.

## 3. Experiment queue (all GPU on Ada, GPTQ only; do in this order)

Prerequisite A (in progress): Ada rebuilt at `/home2/karma/duan-verify` (env installed, FLORES + calibration pool restored, SAE downloaded; gemma-2-2b download running via `fetch_model.sh`). Then: deploy code to `phase1/repo_<commit>`, run the GPTQ gate job (builds INT4/INT6 artifacts; hashes must match `reports/gptq_extension/artifact_hashes.json`), see `reports/gptq_extension/stage_commands.md`.

| # | experiment | cost | gate / decision |
|---|---|---|---|
| B | per-token geometry at layer 12: norm and angle of feature-code change vs residual change vs error-term change; split feature change into on/off flips vs amplitude change | ~0.5 GPU-h | decides whether central question 1 is real |
| C | restoration variants: amplitude-only, flip-only, projection onto the span of active features' decoder directions, random-subspace control (plus residual restoration at layers ~6 and ~18) | ~3 GPU-h + 1-1.5 days code | central question 1 evidence |
| D | amplification hardening: 2 extra GPTQ calibration seeds; matched-L2 Gaussian weight-noise state (NOISE4); baseline-normalised ratio with CIs | ~1.75 GPU-days | if seeds do not reproduce dE>0 with language-cluster CI excluding 0 => "preserved at 6 and 4 bits", no direction; if noise gives similar dE => write "4-bit weight perturbation" |
| E | restoration controls: random-64, norm-matched-64 | ~1 GPU-day | needed for contribution 2 |
| F | output-language switching, 6-9 languages, FP vs INT6/INT4 with language-ID (GlotLID); includes eng/por/sun fallback hypothesis | ~1 GPU-day | validity check of loss-based harm; pre-state rule before looking |
| G (CPU) | identity nulls (kNN-restricted retrieval from saved similarity matrices S; read-side retrieval), statistics pass (resampling unit per number, Holm), survival-threshold curve, GPTQ-only figure regeneration, language-cluster CIs for same-yardstick | none | appendix material |

Order of preference when time is short: A, B, D, E, C, F, G. NAACL-only extras (after 16 Dec): GGUF Q8_0/Q6_K/Q4_K_M and NF4, layers 5/19, Gemma-3-1B with Gemma Scope 2, quantizer-damage curve points (GPTQ INT5/INT3, English-only calibration).

## 4. Calendar

- 7-9 Dec: Ada rebuild finished; B and D queued; CPU items of G.
- 10-12 Dec: C, E; decide by 12 Dec whether EACL is realistic (needs D's seeds + noise control, E, and either B or a clear restoration story); rewrite EACL text around results.
- 13 Dec outside read; 14 Dec submit (only if decided yes); tag `eacl-submitted`.
- 16 Dec-4 Jan: F, NAACL extras, long-paper text. ~5 Jan EACL reviews. 11 Jan NAACL submit (skip if EACL accepted).

## 5. Manual items only the user can do

First-author choice and OpenReview profiles; check Neurocomputing article PII S0925231226022241 (possible INT8/INT4 probes: biggest scoop risk); contact Duan before submitting; verify bibliography entries marked VERIFY (full author names); check the sources the audit could not open or find: Faumi 2026, Marie 2025 (2508.20893), Chimoto 2026 (2601.18306), Kojima 2024, Gurgurov 2507.22608, Alghussin 2026 / 2605.23036, Che & Li 2610.07270, and re-check 2604.05090 (Verma) controls claim; check numbers.tex `nineRatioGptq` (may be the amendment's r statistic, not a median ratio); confirm the central question (section 2).
