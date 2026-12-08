# New experiments and analyses for the SRW paper (proposals, not run)

Written 7 Dec 2026. Scope: experiments **not** on the approved queue in `docs/superpowers/plans/progress-log.md`. That queue is: baseline-normalised ratio + CIs + 2 GPTQ seeds; matched Gaussian weight noise; restoration controls (random-64, norm-matched, SAE+error, residual at L6/L18); Duan-exact BOS rerun; output-language switching × bit-width; identity nulls. Plan Tasks 9 to 11 (GGUF/NF4, layers 5/19, Gemma-3-1B) are also already planned for NAACL. Where a proposal touches one of these, I say so and describe only the new part.

Sources read: the novelty audit and its three notes, the lit-review notes, the 5 Dec plan, the progress log, `paper/srw/eacl-short/main.tex`, `reports/PROJECT_RESULTS.md` (incl. appendix tables A4, A12 to A15), `reports/COMPLETE_FINDINGS.md`, `reports/gptq_extension/RESULTS.md` and `STATUS.md`, `reports/research_sources.md`, and the code layout of `scripts/g0/` and `scripts/g0/gptq_ext/`. No experiment was run. The correlations in §0 come from the rounded per-language tables in `PROJECT_RESULTS.md`. They are descriptive and need recomputing from the CSVs.

---

## 0. Six facts in existing data that shape every proposal

1. **Across quantizers, amplification tracks how damaged the model is.** Median INT4 ratios are 1.54 / 1.36 / 1.22 (legacy RTN / matched RTN / GPTQ). The corresponding median loss gaps are 0.517 / 0.344 / 0.125 nats/token (A12, A13). On 9B the ratios are 1.69 / 1.49 / 1.165. Llama-3.2-1B under legacy RTN shows none (0.86).
2. **Across languages within one quantizer, amplification does not track the loss gap. It tracks the size of the full-precision effect.** These are my computations from A4, A12 and A13.
   - Spearman ρ(per-language INT4 loss gap, INT4 ratio) is +0.20 / −0.06 / +0.06.
   - ρ(FP excess harm, INT4 ratio) is −0.57 / −0.64 / −0.50.
   - The GPTQ ▲ languages (rus, kor, hin, vie, tha, ukr, tel) are mostly ones with small FP effects, e.g. vie 0.012, tel 0.028 and rus 0.073 nats/token. The highest-damage GPTQ languages (hau 0.193, sun 0.189, tur 0.181) have ratios of 0.90 to 1.33.
   - In absolute terms, the median GPTQ increase in excess harm is only **+0.022 nats/token**, positive in 23 of 27 languages.
   - Part of the negative ρ is mechanical: a noisy denominator produces it. This must be checked with split halves.
3. **The GPTQ amplification is fragile.** The pre-set band classifies it as "inconclusive", not "amplified". At the ×0.088 dose of Study G the GPTQ INT4/FP ratio is ≈1.1 (0.187 vs 0.169).
4. **Restoration is strongly non-additive under GPTQ.** All SAE features recover 10.8% of the gap. The SAE error term alone recovers −4.4%. The full residual recovers 41.4% (`STATUS.md`, 28 Oct 07:13).
5. **The GPTQ calibration pool is already multilingual and balanced** (27 languages × 8,192 Wikipedia tokens; `reports/gptq_extension/calibration_freeze.json`). Deployed GPTQ checkpoints are usually calibrated on English only, and that case is untested. GPTQ here is also per-channel (`groupsize: -1`), not the deployed g128.
6. **Per-sentence NLL for every edit config is already on disk**: `items[(lang, config)] = {nll, ntok}` in `transfer_runs/func_inputs/{legacy_eval,gptq_eval}/func_lm_eval_*.pt` and `jobs/rtnm-func-eval-int4/`. Per-token values are not saved. The context-vs-weights split of the group effect at INT4 (C/W/I; A14) **already exists**, so "is amplification upstream or downstream of L12" is not new and is not proposed.

Facts 1 and 2 together are the central puzzle. Across quantizers, the amplification looks like "more damage, more reliance". Across languages it looks like a roughly additive bump that inflates ratios where the FP effect is small. The two best new experiments (E1, E2) are built to resolve this. Each costs nearly nothing to start.

Cost reference (2080 Ti, from `STATUS.md`):
- GPTQ artifact build: ≈19 min.
- Stage-3 eval job (27 languages × 300 sentences, 351 configs): ≈1.4 h per state. A reduced preset (none + K64 + 3 controls) should take ≈0.5 h per state (estimate, scaled by token passes).
- Rescue job: ≈1.5 h per state.
- Study G: ≈3 h per state.
- Stage-1 survival at one bit width: ≈0.75 h.

---

## Ranked summary

| Rank | Experiment | Serves | New GPU (2080 Ti) | Venue | Honest strength |
|---|---|---|---|---|---|
| E1 | What kind of amplification? Additive vs multiplicative, and coupled to local damage vs uniform (language-, sentence-, token-level) | C1 (gates the headline) | 0 now; +2 h token-level | EACL + NAACL | **Strong**: cheap, decisive, protects the main claim |
| E2 | One curve? Amplification as a function of damage across perturbations, with held-out points (GPTQ INT5, g128 INT4/INT3, English-calibrated INT4, noise at 2 extra scales) | C1, practical | 0 now; +5 to 10 h | CPU part EACL; full NAACL | **Strong** |
| E3 | Dense repair ladder at L12: per-language mean shift and low-rank linear corrections vs SAE-feature restoration | C2 | ≈2.5 h + 1 to 2 days code | EACL if done by ~12 Dec; NAACL | **Strong** |
| E4 | Calibration language: English-only and leave-one-language-out GPTQ | C1 mechanism, practical | ≈6 h | NAACL (one EACL sentence if fast) | **Medium-strong**, novel and practical; moderate null risk |
| E5 | Which quantized modules cause the amplification? Attention-only vs MLP-only hybrid states | C1 mechanism | ≈3 h | NAACL | Medium |
| E6 | Backup knock-out: joint L12+L19 language-feature ablation and downstream re-emergence, FP vs INT4 | C1 mechanism (redundancy hypothesis) | ≈4 h on top of plan Task 10 | NAACL | Medium; engineering-heavy, ambiguous readouts |
| E7 | Dose dependence of amplification, plus first-order (gradient) sensitivity along group vs control directions | C1 mechanism | 0 now; +1.5 h | NAACL appendix | Weak-medium |
| E8 | Per-language heterogeneity: script, tier, fertility, FP effect, per-language GPTQ layer error | C1 robustness | 0 (+1 h optional) | Appendix | Weak novelty, defensive value |
| E9 | Ablation sensitivity as a cheap diagnostic of per-language downstream damage | "usefulness" | 0 (+4 h optional) | Appendix at most | **Weak**; mostly circular; recommend only the CPU check |

---

## E1. What kind of amplification is it? (rank 1)

**Question.** Is the INT4 increase in excess harm (group minus control) one of the following?
- (a) Multiplicative in the FP effect ("the model leans harder"), or additive ("a fixed extra cost").
- (b) Concentrated in the sentences and tokens that quantization damaged ("damage-coupled"), or spread uniformly over text the quantized model still predicts well?

**Design.** Three stages, using the same 27 languages, K64 groups and 3 control draws throughout.

1. *Language level (CPU, existing CSVs).* Fit E4_ℓ = α + β·E_FP,ℓ across languages per arm, with E_FP and E4 estimated on disjoint sentence halves to remove denominator-noise bias (fact 2).
   - Multiplicative: α≈0, β>1.
   - Additive: α>0, β≈1.

   Report the absolute increase ΔE (nats/token) with a language-bootstrap CI beside the ratio.
2. *Sentence level (CPU, existing per-sentence `nll`).* For each sentence s, compute ΔE_s = (excess harm at INT4 − at FP) and Δbase_s = (INT4 − FP unedited NLL/token). Pool sentences within language with a language random effect and regress ΔE_s on Δbase_s.
   - Check: is the amplification ratio within the lowest Δbase quartile still >1?
   - Nulls: shuffle the sentence pairing within language; compute split-half reliability across control draws.
   - Run for legacy, matched and GPTQ. They share the FP file, so the arms are paired.
3. *Token level (GPU, ≈2 h).* Add a `--save-per-token` flag to `phase1_func_run.py`. Rerun a reduced preset (none, K64, 3 controls) for FP and GPTQ INT4, saving per-token NLL and the unedited predictive entropy.
   - Composition test: fit h(entropy or baseline loss) = per-token excess harm on FP tokens. Apply h to the INT4 tokens' own baselines and see what share of the INT4 increase it predicts.

**Why novel.** Bhandari & Wade (arXiv 2609.06473) show that a baseline shift can masquerade as an intervention-effect change, and that a 1.1 to 1.2× steering inflation did not replicate. Nobody has decomposed an intervention-effect change under quantization into baseline-coupled vs uniform parts at the item level. The planned "baseline-normalised ratio" divides aggregates. It cannot tell a composition effect from changed reliance, and it does not address the denominator problem in fact 2.

**Cost.** Stages 1 and 2 take a few CPU hours. Stage 3 takes ≈2 GPU-h plus a ≈20-line code change.

**Prediction (pre-stated).**
- (i) Language level: β<1 and α>0 for GPTQ, i.e. closer to additive. The headline should then be the absolute ΔE (≈+0.02 nats/token under GPTQ), with the ratio second.
- (ii) Sentence level: a positive slope (within-language Spearman ≥0.15), but the lowest Δbase quartile still shows ratio >1. That would mean the effect is partly damage-coupled, partly uniform.
- (iii) The FP-fitted h explains less than half of the INT4 increase.

**What would change the story.**
- If the h-composition explains nearly all of the increase, "leans harder" is wrong. C1 becomes "ablation harm scales with local uncertainty, and quantization raises uncertainty". The planned title alternative B must be dropped.
- If the increase is uniform and multiplicative, "Quantized Gemma-2 leans harder on its language features" is justified. That is stronger than the audit currently allows.

**Null/uninteresting risk.** Low for producing *a* result. Medium for producing a sharp one, because per-sentence excess harm is noisy (only 3 control draws).

**Venue.** EACL: one sentence and one number in the C1 paragraph. Report ΔE in nats beside the ratio, and state whether the effect is damage-coupled. NAACL: a figure panel.

---

## E2. Is there one curve? Amplification vs damage across perturbations (rank 2)

**Question.** Does one monotone function of model damage predict group-effect amplification for every perturbation: RTN, GPTQ, other bit widths, group sizes, calibration sets and Gaussian noise? Or do some perturbations of equal damage amplify more or less? The second outcome would make the effect perturbation-specific.

**Design.**
- *CPU stage (now).* Collect the points that already exist:
  - 2B legacy ladder INT8 to INT4 (retentions 1.01, 1.03, 1.04, 1.13, 2.14 macro / medians in A4);
  - matched and GPTQ INT6/INT4;
  - 9B three arms × INT6/INT4;
  - Llama legacy INT8/INT6/INT4.

  Then plot the absolute ΔE and the median ratio against the loss gap (same sentences, from the eval jobs' "none" config).
- *GPU stage (held-out points, chosen to change damage without changing bit width).* Run in this order:
  1. GPTQ INT5;
  2. GPTQ INT4 g128;
  3. GPTQ INT3 g128 (per-channel INT3 is likely catastrophic);
  4. GPTQ INT4 calibrated on English only (shared with E4);
  5. Gaussian noise at 0.5× and 2× the planned NOISE4 per-matrix L2, reusing Task 3's `gaussian_matched_noise`.

  Freeze the fitted curve (e.g. isotonic, or ΔE = a·gap^b) on the CPU points *before* the GPU points are run. Then score each held-out point as inside or outside the curve's 95% band. Candidate x-axes: (a) loss gap; (b) relative L12 residual error ‖x_q − x_fp‖/‖x_fp‖; (c) Gupte et al.'s covariance-weighted "perturbation energy" (arXiv 2608.25941). For (c), GPTQ minimises an activation-weighted error, so this axis may separate GPTQ from noise at equal L2.

**Why novel.** The audit's planned noise control is one point at one L2. It answers "GPTQ-specific or not". It cannot say *how* amplification scales. Bhandari & Wade compare only INT8 and NF4. No prior work relates intervention-effect change to the size or type of the weight perturbation. A curve also turns C1 from a single 1.22× number, which sits in a range that failed to replicate elsewhere, into a dose-response across about 15 points. That is much harder to dismiss.

**Cost.** Each GPTQ point is ≈0.3 h build + 0.5 to 1.4 h eval: ≈1 to 1.7 h. Each noise point is ≈0.5 to 1.4 h. The total is ≈5 GPU-h with the reduced preset and ≈10 with the full one. g128 needs a check that `gptq_ext/upstream` honours `groupsize` (the freeze sets −1). It needs a new freeze/amendment entry.

**Prediction.**
- RTN and GPTQ points lie on one curve in ΔE vs loss gap.
- GPTQ INT5: ratio within 1.0 to 1.1.
- INT4 g128: between GPTQ INT6 and INT4.
- INT3 g128: ratio >1.3 and ΔE larger than GPTQ INT4.
- Matched-L2 noise: a much larger loss gap than GPTQ INT4, but on the same curve.
- Llama's point lies off the curve (family-specific).

**What would change the story.**
- *On-curve everywhere:* "group-effect amplification is a general property of a degraded Gemma-2, set by damage size". This is useful, because it predicts amplification for any format from its loss gap. The title should then say "weight perturbation", as the audit anticipated.
- *GPTQ or calibration points off-curve:* the effect depends on the perturbation's structure. This is the more novel outcome.
- *English-calibrated GPTQ off-curve in a language-specific way:* this links to E4.
- Fact 2 already warns that within one quantizer, languages do *not* follow the loss gap. So the curve may hold only for medians. That is still a reportable and honest finding.

**Null risk.** Low for the CPU stage. Medium for the GPU stage: INT3 may collapse languages and confound ΔE. Use the planned output-language check to interpret it.

**Venue.** EACL: the CPU-stage figure or one sentence ("amplification grows with loss gap across 3 quantizers × 2 widths × 2 sizes"). NAACL: the full curve with held-out points. This also covers the "other bit widths" and "deployment group size" angles without AWQ.

---

## E3. Dense repair ladder at layer 12 (rank 3)

**Question.** Restoring 64 language features recovers ~2%, all SAE features ~11%, and the full residual ~41% of the INT4 gap. Is the restorable L12 damage low-rank and language-conditional, but outside the SAE dictionary? Or is it high-dimensional and token-specific?

**Design.**
- Build FP and GPTQ-INT4 L12 residual caches at the same tokens on FLORES **dev** (fitting) using `build_donor_cache`. Evaluate on **devtest** with the existing lower/upper split.
- Corrections applied to x_q, recovery reported as % of the INT4 loss gap per language:
  - (a) global mean shift μ = E[x_fp − x_q];
  - (b) per-language mean shift μ_ℓ;
  - (c) ridge-fitted rank-k linear map x_q ↦ x_q + U V^T(x_q − m), k ∈ {1, 2, 8, 64}, global vs per-language;
  - (d) the same map restricted to the span of the language's 64 decoder directions (the fair "SAE-subspace" counterpart);
  - (e) the existing oracle residual patch (41%).
- Fit on dev, test on devtest. Also test on the six-language Wikipedia panel for out-of-domain transfer.

**Why novel.**
- LCD (Thomas, arXiv 2608.11786) recovers 70 to 83% of the non-Latin perplexity gap with *learned per-language rank-2 weight corrections at every layer*, and finds the useful subspace "effectively one-dimensional" for Arabic and Japanese. This is the strongest adversarial reading of C2 (audit §Restoration).
- AxBench (2501.17148), arXiv 2604.16697 and CLaS-Bench (2601.08331) find mean-difference directions beat SAE features for steering.
- No one has put SAE-feature restoration next to dense activation-level corrections for quantization repair.

**Cost.**
- Caches: ≈0.5 GPU-h.
- Fitting: minutes (d=2304, ≈25k tokens per language).
- Eval: one rescue-like job with ≈12 configs, ≈1.5 to 2 GPU-h.
- Code: a new edit type ("add vector / apply low-rank map") in `phase1_func_run.py`'s config machinery, 1 to 2 days with tests.

**Prediction.**
- (a) ≈2 to 5%;
- (b) somewhat above (a);
- (c) rank-8 global 10 to 20%, per-language 15 to 30%;
- (d) ≤5%, i.e. the language-feature subspace is not where the restorable damage is.

**What would change the story.**
- *Per-language rank ≤2 recovers ≥25%:* L12 damage is language-conditional and low-rank, as LCD suggests, but **not aligned with SAE language features**. C2 becomes sharper: "language-specific damage exists, but not in the language features".
- *Dense corrections also stay ≤11%:* SAE features are not uniquely poor handles; the restorable damage at L12 is token-specific. C2 then rests on the 11 vs 41 gap and the non-additivity in fact 4.

**Null risk.** Low: some number comes out of every arm. The risk is overfitting (ridge, dev/devtest split) and token-misaligned means.

**Venue.** EACL: one row added to the restoration sentence if done by ~12 Dec. NAACL: a figure. A NAACL-only extension is to restore language features at several Gemma Scope layers at once (L6/12/18/24). That is the direct analogue of LCD's "every layer". It needs Task 10's selections at other layers.

---

## E4. Calibration language: English-only and leave-one-out GPTQ (rank 4)

**Question.** Changing only the GPTQ calibration set changes per-language damage at fixed bit width. Does it change each language's group-effect amplification? Does the usual deployed setting (English-only calibration) damage exactly the languages whose features it then makes the model lean on?

**Design.** GPTQ INT4, settings identical to the freeze, with these calibration pools:
- (i) the existing multilingual pool;
- (ii) English-only, same 221k-token budget, Wikipedia, disjoint from FLORES. This needs an English pool built with `gptq_ext/calibration.py`;
- (iii) leave-one-language-out for three languages chosen *a priori* to span script and tier (e.g. tha, amh, hin). This needs only subsets of the existing pool.

Measure per-language loss gap, K64 excess harm (reduced preset), stage-1 survival at INT4, and optionally group-restoration share. Analysis: does ΔE_ℓ change with the loss-gap change Δgap_ℓ across languages? For leave-one-out, does the held-out language's ΔE rise relative to its value under the full pool?

**Why novel.**
- Calibration language is known to matter behaviourally: Chimoto et al. (EACL 2026, arXiv 2601.18306), which attributes failures to activation-range differences; LCD (2608.11786), which blames English C4 calibration for 2 to 4× non-English damage; Marie & Fujita (2508.20893).
- There is counter-evidence: Borgersen & Goodwin (2503.03592) and UniComp (2602.09130).
- None of these looks at features or interventions. The repo's own GPTQ caveat says "a different or smaller calibration text would be a new experiment" (`gptq_extension/RESULTS.md` §6).
- This is also the only manipulation that changes per-language damage *within* a bit width. It is therefore the cleanest test of the cross-quantizer vs cross-language puzzle in fact 2.

**Cost.**
- English pool: CPU download.
- (ii): build 0.3 h + reduced eval 0.5 h + stage-1 0.75 h (+ rescue 1.5 h optional) ≈ 1.5 to 3 GPU-h.
- (iii): 3 × (0.3 h build + ≈0.1 h single-language eval) ≈ 1.2 GPU-h.
- Total ≈ 3 to 6 GPU-h.

**Prediction.**
- English-only calibration raises INT4 loss gaps for non-English languages (largest for non-Latin scripts) and leaves English roughly unchanged.
- Per-language ΔE change correlates positively with Δgap (Spearman ≥0.4 over 26 languages).
- Leave-one-out raises the held-out language's gap and ΔE modestly.

**What would change the story.**
- *ΔE follows Δgap:* "the English-calibrated deployment leans harder on exactly the languages it damages". This is a practical, novel statement, and causal evidence for damage coupling at fixed bits.
- *Loss gaps move but ΔE does not:* amplification is not a damage effect. That undercuts the E2 curve and points to bit-width structure, which should be reported as such.
- *Loss gaps barely move:* this would replicate the Borgersen & Goodwin null for per-channel GPTQ on Gemma-2-2B. It is interesting for the quantization literature but not for C1.

**Null risk.** Moderate. Per-channel 4-bit GPTQ with damping may be insensitive to the calibration language at 8k tokens per language.

**Venue.** NAACL (a half page). EACL only as one sentence if (ii) finishes by ~12 Dec. Its English-only point is also an E2 held-out point, so queue it with E2.

---

## E5. Which quantized modules produce the amplification? (rank 5)

**Question.** Is the INT4 amplification produced by quantized MLPs or by quantized attention? Is it produced in the blocks above L12, the blocks below, or both? The existing C/W split covers below/above, but for fixed FP amplitudes and not by module type.

**Design.**
- Build hybrid states from the existing GPTQ-INT4 artifact, with no new calibration: (a) MLP weights quantized and attention FP; (b) attention quantized and MLP FP.
- Optionally (c): MLP quantized only in blocks 13 to 25.
- Run the reduced eval preset on each.
- Report ΔE, ratio and loss gap. Place each hybrid on the E2 curve.

**Why novel.**
- Chang et al. (EMNLP 2025, arXiv 2506.12044) localise 3-bit *loss* damage to upper-layer MLP down-projection and gate outputs.
- LCD finds o_proj/down_proj worst.
- Nobody localises the change in an *intervention effect* by module.

**Cost.** ≈0.5 to 1.4 h per hybrid: ≈2 to 3 GPU-h. A small wrapper change in `gptq_ext/run_with_weights.py`. The hybrids are not GPTQ-consistent, because GPTQ compensates sequentially. State this explicitly. It is the same caveat as the existing prefix/suffix hybrids.

**Prediction.** MLP-only quantization reproduces most of ΔE and of the loss gap. Both hybrids lie on the E2 curve.

**What would change the story.** If attention-only reproduces the amplification with a small loss gap, amplification is specifically about how context, including language identity, is routed. That would be a strong mechanism sentence, linking to the BOS/sink literature (IntactKV 2403.01241; Owen et al. 2503.22329).

**Null risk.** Medium: the most likely outcome is "both contribute, roughly in proportion to damage", which is less interesting.

**Venue.** NAACL, one paragraph.

---

## E6. Backup knock-out across layers (rank 6)

**Question.** Does the quantized model lose a downstream "backup" that, at full precision, partly rebuilds the language signal after L12 ablation? This is the "lost redundancy" hypothesis, which the audit says must stay a hypothesis.

**Design.** Extends plan Task 10, which already selects language features at layers 5 and 19 and ablates them singly. The new parts:
- (a) **Re-emergence.** After L12 K64 ablation, measure the activation mass of the same language's L19 selective features relative to the unablated run (ρ_FP vs ρ_INT4, each normalised to its own unablated state).
- (b) **Joint ablation.** L12 K64 + L19 K64 together vs singly, against matched controls at both layers. Compute an interaction term (joint − sum), FP vs INT4, and the amplification ratio of the joint edit.

The second edit needs a hook inside the upper stack; the current code splits only at L12. The readouts in (a) come from the same forward passes.

**Why novel.**
- Deng et al. (2505.05111) report within-layer synergy at FP.
- Gurgurov et al. (2507.22608) report "fallback" mechanisms when language neurons are deactivated.
- Singh & Sajjad (AACL 2025) find that quantization changes neuron redundancy differently across models.
- Nobody tests backup/compensation under quantization. The self-repair literature (e.g. McGrath et al. 2023, "Hydra effect"; Rushing & Nanda 2024) is outside the audit notes; verify before citing.

**Cost.** ≈4 GPU-h beyond Task 10 (FP and INT4, joint and single configs, controls), plus 1 to 2 days of code.

**Prediction.**
- *Redundancy:* ρ_FP > ρ_INT4; the FP interaction is more superadditive than the INT4 one; the joint-ablation ratio is closer to 1 than the single-layer ratio.
- *Steeper downstream landscape instead:* ρ is equal in both models, and the joint ratio is at least the single-layer ratio.

**What would change the story.** A clean redundancy result would let the paper state a mechanism for amplification, with explicit hedges. A null result removes "lost redundancy" from the paper's hypothesis list.

**Null/ambiguity risk.** High.
- L19 SAE activations themselves drift under INT4 (survival at INT4 is ≈30%), so the re-emergence readout is noisy.
- Joint ablation at two layers may saturate harm.

**Venue.** NAACL only.

---

## E7. Dose dependence and first-order sensitivity (rank 7)

**Question.** Is amplification a near-linear "steeper loss surface" effect that is the same for group and control directions? Or does it appear only at large doses, where any backup would saturate?

**Design.**
1. *CPU.* From Study G curves (FP, INT6, INT4 for all arms; `gain_study/results/curves.csv`, `results/gain/{rtnm,gptq}/curves.csv`), compute the INT4/FP excess ratio at each down-dose (0.35, 0.18, 0.088, 0). Fact 3 suggests GPTQ ≈1.1 at ×0.088 and 1.22 at zero; check this on one estimator.
2. *GPU.* Compute g = ∂L/∂x₁₂ (reusing the transfer study's gradient code, `phase1_transfer_gradient_check.py`) for FP and GPTQ4. Compare the directional derivatives g·Δ along the K64 removal vector, along the control vectors, and along 8 norm-matched random directions.

**Why novel.** Lee & Heimersheim (2410.12555) study direction-dependent sensitivity at FP only. Nobody compares it under quantization.

**Cost.** CPU stage: free. GPU stage: ≈1.5 GPU-h.

**Prediction.** The ratio grows with dose. The first-order slopes steepen at INT4 by similar factors for group and controls, so the *linear* part of the amplification is generic.

**Why weak.** The dose-response is strongly convex (FP harm 0.022 at ×0.35, 0.262 at zero), so first-order terms explain little of the full-ablation effect. The likely conclusion, "nonlinear and partly generic", is honest but not exciting.

**Venue.** NAACL appendix. The CPU dose table could be one EACL clause.

---

## E8. Per-language heterogeneity (rank 8)

**Question.** Which language properties predict per-language ΔE and ratio? Candidates: FP effect size, script (Latin vs not), tier, tokenizer fertility (already computed in `reports/phase1/mask/eq/language_level/`), INT4 survival, loss gap. Add per-language GPTQ output error ‖(W_q − W)X_ℓ‖ per layer, as a mechanistic version of LCD's calibration-mismatch argument.

**Design.**
- A mixed model over 27 languages × 3 arms (+ 9B), with split-half denominators as in E1.
- Pre-register the predictor list.
- The optional GPU part is one pass hooking every linear input for 50 sentences per language: ≈1 GPU-h.

**Why it is weak.**
- n = 27 languages, with predictors heavily collinear (script ↔ tier ↔ fertility).
- Fact 2 already shows the dominant correlate is the FP denominator.
- The literature gaps exist: no paper tests fertility × quantization (lit-review note); Soualhi 2608.09941 names it without testing it. But a null here is likely and not very informative.

**Value.** Defensive. It is the table a reviewer will ask for ("is amplification a low-resource effect?"; the current answer appears to be no).

**Venue.** Appendix.

---

## E9. Ablation sensitivity as a cheap diagnostic (rank 9, weak)

**Question.** Does per-language group-ablation sensitivity, or its amplification, predict per-language downstream damage (Belebele accuracy drop, or FLORES chrF drop) beyond the per-language perplexity increase?

**Honest assessment.** As framed in the brief, this is mostly circular.
- Measuring ablation sensitivity on a quantized model needs the quantized model and a loss evaluation. That evaluation already gives the per-language perplexity change, the cheaper and more direct "no-benchmark" diagnostic.
- Fact 2 shows amplification is uncorrelated with the per-language loss gap under GPTQ, so it is unlikely to track downstream damage either.
- Only 18 Belebele languages exist, at 43% accuracy.
- LCD reports that perplexity recovery is already an unreliable proxy for downstream accuracy.

**Recommendation.** Do only the CPU check: partial Spearman of ΔE vs Belebele INT4 accuracy drop, controlling for the loss gap, over 18 languages in 3 arms, using existing `analysis_*_mc/accuracy.csv`. Report it in an appendix only if it is clearly non-zero. Do not spend GPU on it. A diagnostic computed from the **FP model only**, which would predict which languages a quantizer will hurt *before* quantizing, would be useful. It is a different paper, and nothing here supports it yet.

---

## Considered and not ranked

- **AWQ.** AutoAWQ is archived and Gemma-2 support needed a PR (methods note). It adds a quantizer, not a question. The E2 g128 and English-calibration points cover the "deployed GPTQ" gap more cheaply.
- **NF4/GGUF and Gemma-3-1B.** Already plan Tasks 9 and 11. If they run, add their (loss gap, ΔE) points to the E2 curve; that is the only new analysis they need.
- **Real integer kernels.** Fake quantization uses the same weights. Kernel differences are arithmetic noise, so there is little science to gain on a 2080 Ti.
- **Quantized 9B.** Does not fit in 11 GB. Existing 9B GPTQ results (run on the RTX PRO 6000) enter E2 as CPU points.
- **Belebele at 4 bits.** The audit says it is not worth GPU time, and I agree.

---

## Recommended shortlist for the next 10 days (7 to 17 Dec)

Ada is still being rebuilt (progress log), so the first two days should be CPU-only. All three items reuse existing code paths.

1. **E1 stages 1 and 2 (CPU, 7 to 9 Dec), then stage 3 (≈2 GPU-h, queue ~10 Dec).**
   - Do this first because it decides how C1 is worded in the EACL draft: absolute ΔE vs ratio; damage-coupled vs uniform; whether "leans harder" survives.
   - It also tells you whether the planned "baseline-normalised ratio" is the right headline statistic.
2. **E2 CPU curve (8 to 9 Dec); GPU held-out points queued with the planned noise job (10 to 13 Dec).**
   - The held-out points are GPTQ INT5, GPTQ INT4 g128, English-calibrated GPTQ INT4, and noise at 0.5× and 2×. Use the reduced preset, ≈5 to 7 GPU-h.
   - Freeze the curve and its x-axis *before* the GPU points land.
   - This makes the planned matched-noise control interpretable rather than a single pass/fail point.
   - It also delivers the most valuable arm of E4 (English-only calibration) inside the window. Leave-one-out and rescue for E4 follow after EACL.
3. **E3 dense repair ladder (code 10 to 12 Dec, run ≈2.5 GPU-h by 12 Dec, write 13 Dec).**
   - This is the cheapest way to pre-empt the LCD/AxBench reading of C2 and to turn "2 / 11 / 41%" into a ladder with a non-oracle learned repair.
   - If it slips past 12 Dec, keep it for NAACL. EACL can still go out with the planned restoration controls.

After EACL (from 16 Dec): finish E4 (leave-one-out, rescue), then E5. Run E6 only together with plan Task 10. Keep E7 and E8 as CPU appendix items and drop E9 unless the CPU check is striking.

**Decision rule to state now.** If E1 finds the INT4 increase is a baseline-composition effect, *and* E2 places GPTQ and noise on one damage curve, retitle C1 around "ablation sensitivity scales with weight-perturbation damage". Move restoration (E3 plus the planned controls) and BOS forward. This is the audit's fallback, now with a positive, quantitative replacement claim.
