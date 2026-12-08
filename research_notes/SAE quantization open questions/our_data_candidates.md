# Open questions our own data is already half-way to answering

Written 7 Dec 2026. Scope: candidate research questions that come from anomalies in **our** tables, not from the literature. No paper or repo file was edited, and no GPU was used. Sources read: the novelty audit, `reports/srw_new_experiment_proposals.md`, `out/srw/e1_amplification/report.md`, `reports/PROJECT_RESULTS.md` (incl. A4, A5, A11-A15), `reports/COMPLETE_FINDINGS.md`, `docs/superpowers/plans/progress-log.md`, `out/srw/symmetric_table.csv`, the rescue reports (`reports/functional_validation/results/rescue/`, `reports/gptq_extension/results/stage3/analysis_{gptq,rtnm}_rescue/`), and `.../analysis_gptq_eval/fidelity.csv`. I also skimmed the three sibling notes in this folder.

**New numbers in this note.** Numbers marked **[new]** come from CPU checks I ran this session. Their inputs are saved files:
- the `stats` and `items` dicts in `../transfer_runs/func_inputs/{gptq,rtnm,legacy}_rescue/func_lm_eval_INT*.pt` and `gptq_eval/func_lm_eval_{FP,INT4}.pt`;
- `fidelity.csv`;
- the E1 `language_level.csv` and `sentences.csv`.

The scripts are throwaway code in the session scratchpad. Recompute before quoting anything in a paper. Rank correlations are Spearman over 27 languages and descriptive: there is no multiplicity correction, and several were chosen after seeing the data.

---

## Ranking at a glance

Scores run from 1 to 5. "Feasible" means feasible by 11 Jan 2027 on one 2080 Ti.

| Rank | Candidate question (short) | Importance | Closeness | Feasible | GPU needed | Honest strength |
|---|---|---|---|---|---|---|
| **1** | **Do JumpReLU SAE codes overreact to small weight perturbations, with the error term cancelling them, so SAE-level accounts mislocate quantization damage?** | 5 | 5 | 4 | ~4-5 h + 1-1.5 d code | **Strong.** Five independent signals in existing data. It also contradicts a sentence now in both drafts. |
| 2 | Is the restorable 4-bit damage at L12 language-conditional and low-rank, but orthogonal to the language's SAE features (the LCD test)? | 4 | 4 | 3 | ~2.5 h + 1-2 d code | Medium-strong. Same as proposal E3; partly a sub-arm of #1. |
| 3 | Why does 4-bit quantization *reduce* the need for language features in some Latin-script languages (por, sun, eng, pol) and raise it in others? | 3 | 5 | 4 | ~1-2 h, rides on planned Task 5 | Medium-weak. The pattern is reproducible across quantizers; the mechanism is ad hoc and n is small. |
| 4 | How much of the unrepaired gap is due to the BOS / attention-sink position, which none of our patches restore? | 2-3 | 4 | 5 | ~1-1.5 h + 0.5 d code | Weak-medium. Cheap and links C2 with C3, but it is likely a small effect in known territory (IntactKV). |
| 5 | Where in depth is restorable damage added, and does SAE-code faithfulness change with depth? | 3 | 4 | 4 | ~1-2 h (partly on the approved queue) | Weak as a separate question: the residual curve replicates Chang et al. Use it as an extension of #1. |
| 6 | Do fertility, script or full-precision effect size (zho 7.6 vs ben 0.01) explain the per-language heterogeneity? | 2 | 3 | 5 | 0 | **Weak.** n = 27 and the predictors are collinear (ρ ≥ 0.97). Appendix table only. |

The user's other examples are folded in:
- **"Massive-activation / high-norm tokens."** In Gemma-2 the massive activations sit at BOS (Owen et al. 2503.22329, as cited in the audit). BOS is excluded from scoring and from every patch, so this question reduces to #4. Per-token NLL is not saved. E1 found the INT4 increase spread uniformly over sentences, not concentrated in high-loss ones.
- **"Do quantization errors align with language-feature directions or with the SAE error subspace?"** Answered in part by #1 (alignment with the error subspace) and by #2 (alignment with language features).
- **"Fertility or script."** This is #6.

**Recommendation.** Build the paper's single open question around **#1**: *"Can a sparse autoencoder localize weight-quantization damage at all?"* It is the only candidate where (a) our existing data already contains a striking, reproducible anomaly; (b) the answer matters to everyone using SAEs to audit compressed or fine-tuned models, not only to multilingual work; and (c) it has a multilingual hook: the anomaly is strongest for the languages the SAE reconstructs worst. The language-causality result (C1) stays as the precondition. Make #2 a sub-arm of the #1 restoration job. Run #3 only inside the already-approved output-language job.

### Action item before the EACL submission (no GPU needed)

Both drafts contain a sentence our own data does not support:
- `paper/srw/eacl-short/main.tex` l.41: "The jump from 11% to 41% means most restorable damage sits in the SAE error term".
- l.68 of the same file, and `naacl-long/main.tex` l.37, have similar wording.

**The error-term-only patch already exists in our data, and it makes the 4-bit model worse:** −4.4% [−5.6, −3.3] of the gap under GPTQ (`analysis_gptq_rescue/report.md`). Restoring the error term alone does not repair; only the error term *together with* the feature part does.

Suggested replacement: "Neither the SAE-feature part nor the error part of the layer-12 state repairs much on its own (11% and −4%); together they repair 41%. The damage is not localized in either part of the SAE decomposition."

The planned "SAE-plus-error sanity check" \todo is also already satisfied. By construction, x_all + x_err − x_q = x_fp (`scripts/g0/phase1_func_intervene.py`, `apply_edit` docstring), so the "full" patch is exactly "all features + error".

---

## 1. Do JumpReLU SAE codes overreact to small weight perturbations? (rank 1)

**Sharp question.** When quantization moves the layer-12 residual stream only a little, does the JumpReLU SAE split that move into a *larger* change in its feature codes and a nearly equal and opposite change in its error term? If so, every SAE-feature-level account of quantization damage is systematically unfaithful: survival, restoration and localization alike. The distortion should be worst for mild quantization and for languages the SAE reconstructs poorly.

### Evidence already in our data

**(a) Restoration is strongly non-additive, under every quantizer.**

Let x_q be the quantized model's layer-12 residual. The all-features patch is x_q + Δrecon. The error patch is x_q + Δerr. The full patch is x_q + Δrecon + Δerr = x_fp. All three are exact in activation space, so only the loss is non-additive.

| state | all SAE features | SAE error term only | whole residual | interaction (full − all − error) |
|---|---|---|---|---|
| legacy RTN INT5 | −0.2% | −6.2% | 29.7% | +36 pts |
| legacy RTN INT4 | 17.4% | 1.1% | 39.3% | +21 pts |
| matched RTN INT4 | 13.7% | −2.4% | 35.2% | +24 pts |
| GPTQ INT4 | 10.8% [9.4, 11.9] | −4.4% [−5.6, −3.3] | 41.4% [40.2, 42.4] | +35 pts |

Sources: `functional_validation/results/rescue/report.md`, `gptq_extension/results/stage3/analysis_{rtnm,gptq}_rescue/report.md`.

The milder the perturbation, the less the SAE-feature patch recovers and the more negative the error patch becomes. At legacy INT5, restoring all 16k features recovers *nothing*, while the residual recovers 30%.

**(b) The interaction is systematic, not driven by outliers. [new]** Per sentence, gain(full) − gain(all) − gain(error) is positive in 67-100% of sentences per language under GPTQ INT4, with median about 89%. Source: the `items` dict of `gptq_rescue/func_lm_eval_INT4.pt`.

**(c) The SAE code moves more than the residual it encodes. [new]** Each job's `stats` field records the mean over tokens of ‖x′ − x‖/‖x‖ for each patch. Medians over the 27 languages:

| state | ‖Δ‖/‖x‖ (whole) | ‖Δrecon‖/‖x‖ | ‖Δerr‖/‖x‖ | ‖Δrecon‖/‖Δ‖ | implied cos(Δrecon, Δerr) |
|---|---|---|---|---|---|
| GPTQ INT6 | 0.060 | 0.078 | 0.087 | **1.27** | **−0.73** |
| matched RTN INT6 | 0.083 | 0.094 | 0.109 | 1.11 | −0.66 |
| legacy RTN INT6 | 0.095 | 0.103 | 0.119 | 1.06 | −0.63 |
| GPTQ INT4 | 0.246 | 0.202 | 0.253 | 0.81 | −0.41 |
| matched RTN INT4 | 0.345 | 0.262 | 0.335 | 0.75 | −0.34 |
| legacy RTN INT4 | 0.425 | 0.311 | 0.392 | 0.73 | −0.28 |

Across all six (quantizer × bit-width) points, the anti-alignment grows monotonically as the perturbation shrinks. At GPTQ INT6 the code change is 27% *larger* than the residual change it is supposed to describe. At every state the error part of the perturbation is about as large as the whole perturbation.

Caveat: the "implied cosine" comes from per-token *mean* norm ratios through the law of cosines, so it is approximate. A per-token computation is needed (G1 below). The monotone ordering is the robust part.

**(d) Per language, the anomaly tracks how badly the SAE reconstructs the language. [new]** GPTQ INT4, 27 languages:
- The interaction share correlates with FP fraction of variance unexplained (FVU, from `fidelity.csv`) at ρ = +0.93.
- The error-only patch correlates with FVU at ρ = −0.75; the whole-residual patch at ρ = +0.73.
- Implied cos correlates with FVU at ρ = −0.82, and with the interaction at ρ = −0.89.
- Worst cases:
  - lao: all-features patch −15%, error patch −20%, whole residual 43%;
  - khm: −3%, −14%, 49%;
  - amh: −0.3%, −4%, 49%.

  For these poorly reconstructed languages, restoring every SAE feature makes the 4-bit model *worse*.
- Caveat: FVU is collinear with tokens per sentence (ρ = 0.97, a fertility proxy) and with residual RMS norm (ρ = −0.99). With 27 languages we cannot say which of the three drives this.

**(e) It fits the read/write calibration.** In `out/srw/symmetric_table.csv`, at 6 bits the read side (thresholded activations) drifts about 1.7× more than the write side in every arm: GPTQ 5.0 vs 2.9 floor units, matched 7.1 vs 4.1, legacy 8.0 vs 4.7. At 4 bits the two sides are comparable (ratio 0.86-0.93). A discontinuous encoder overreacting to small perturbations predicts exactly this pattern. The measurement-validity study also finds that at GPTQ INT4 the median feature loses 27% of its active tokens (PROJECT_RESULTS §4.13), so on/off flips are common.

**Mechanism hypothesis (to test, not to claim).** JumpReLU zeroes a feature below its threshold θ and passes the full value above it. A small shift in pre-activation can flip a feature on or off, which changes the reconstruction by at least θ·d_f while x barely moves. The error term absorbs the complement. Δrecon and Δerr are therefore anti-aligned by construction for flipped features. Patching either part alone re-injects a jump of at least θ without its compensation, which pushes the state off-distribution.

### Extra analysis

- **CPU (now, ≈0.5 day).**
  - Turn (a)-(d) into a table with sentence-cluster bootstrap CIs for the interaction per arm and state.
  - Regress the per-language interaction on FVU and tokens per sentence. Report the collinearity honestly.
  - Add legacy INT5 norms if the INT5 rescue item file can be fetched; only FP/INT4/INT6 are local in `legacy_rescue/`.
- **GPU G1, geometry pass (≈0.5 GPU-h).**
  - Run the lower stack (blocks 0-12) only, for FP, GPTQ INT4, GPTQ INT6 and the planned NOISE4 model, on 27 languages × 100 sentences, with BOS excluded.
  - Per token, compute online: ‖Δ‖, ‖Δrecon‖, ‖Δerr‖ and the exact cos(Δrecon, Δerr).
  - Split Δrecon into a *flip* part (features active in exactly one model) and an *amplitude* part (active in both), with each part's cosine to Δerr and its share of ‖Δrecon‖².
  - Code: about 100 lines reusing `build_donor_cache` and `encode_valid`.
- **GPU G2, restoration variants (≈3 GPU-h for INT4 + INT6 on a reduced preset; 1-1.5 days of code with tests).** Add new edit kinds to `apply_edit`:
  - (i) amplitude-only restore;
  - (ii) flip-only restore;
  - (iii) decoder-span projection restore, x_q + P_S Δ, where S is the span of the decoder rows of the features active in either model at that token;
  - (iv) a random subspace of the same dimension, as a control;
  - (v) optionally, the same projection onto the K64 language span vs matched-control spans. This is the cheap version of #2.
- **Optional (+1 h).** Repeat G1 at L6 and L18 with the Gemma Scope SAEs there, in the same job as the approved residual-restoration controls at L6/L18 (this is #5).

### Pre-stated predictions

1. **P1.** Per-token median cos(Δrecon, Δerr) is below −0.3 at GPTQ INT4 and below −0.5 at GPTQ INT6. ‖Δrecon‖ > ‖Δ‖ at INT6.
2. **P2.** Threshold flips contribute ≥ 50% of ‖Δrecon‖² at INT6 (≥ 35% at INT4). The flip part is more anti-aligned with Δerr than the amplitude part.
3. **P3.** The decoder-span projection restore recovers ≥ 25% of the INT4 gap, well above the 11% of the code patch. It beats a random subspace of equal dimension by at least 2×. Amplitude-only restore ≥ the all-features restore.
4. **P4.** The per-language interaction rises with FVU (ρ ≥ 0.6) at INT6 too, and in the noise arm.
5. **P5.** Gaussian NOISE4 shows the same cancellation at matched ‖Δ‖. That would make this an SAE property, not a GPTQ property.

### What would falsify it

- **Per-token |cos| < 0.1.** Then the non-additivity comes from downstream nonlinearity, not from cancellation inside the SAE decomposition. The question degrades to "why is loss non-additive in this split", which is much less interesting.
- **Flips < 25% of ‖Δrecon‖² and span projection ≈ 11%.** Then the damage really lies outside the dictionary's span. That is a positive "dark matter" answer (cf. Engels et al. 2410.14670), and it would make the draft's original wording defensible, scoped to "the dictionary's span" rather than "the error term". Still a result.
- **NOISE4 differs from GPTQ at matched ‖Δ‖.** Then the cancellation is GPTQ-specific. That would be a more interesting outcome for the quantization community, and the title should say so.

### Null risk

Low that we get a clean answer, because each branch is informative. Medium that the *threshold-flip* mechanism specifically is confirmed: encoder/decoder mismatch in amplitude changes could also produce anti-alignment. The main risk is engineering: new edit kinds, and per-token geometry with BOS and padding excluded.

### Why the community cares

SAEs are being used as audit tools for compressed and modified models:
- Duan 2606.03002 (quantization survival);
- Gupte et al. 2507.15977 (frozen SAEs on pruned Gemma-2-2B);
- Borobia et al. 2603.25325 (pruning).

Whether the SAE error term matters is an open methodological question: Engels et al. 2410.14670, "dark matter"; Lee & Heimersheim 2410.12555 (random-direction baseline for error-term sensitivity); Delisle & Tan 2611.13548 (SAE metrics confounded by massive activations; abstract only, per the sibling note).

A result that "JumpReLU codes amplify small perturbations and the error term cancels them, most of all for poorly reconstructed (low-resource, high-fertility) languages" would change how every such audit is read. It also offers a second, non-BOS reason why Duan sees heavy "feature damage" at INT6 while perplexity stays flat.

The JumpReLU architecture paper (Rajamanoharan et al., arXiv 2407.14435) and Marks et al., "Sparse Feature Circuits" (arXiv 2403.19647, error nodes) are relevant. Both are cited from memory and must be verified before citing.

### Venue fit

- **EACL (15 Dec):** the CPU table (a)-(d) as one paragraph, plus the corrected restoration sentence.
- **NAACL (11 Jan):** the full G1/G2 answer, as the paper's central question.

---

## 2. Is the restorable damage language-conditional and low-rank, but not in the language features? (rank 2)

**Sharp question.** Is the restorable 4-bit damage at layer 12 concentrated in a few *language-specific* directions, as Language-Conditional Dequantization reports for learned per-language rank-2 weight corrections (LCD, arXiv 2608.11786, as cited in the audit)? If so, are those directions orthogonal to the span of the language's 64 SAE features?

### Evidence

- The group patch recovers 2.0% vs 1.1% for matched controls (GPTQ rescue report). That is above controls but small.
- **[new]** Per language, the group's restoration share tracks how far the group's own code moved: ρ = +0.70 between `rs_group` and ‖Δ_group‖/‖x‖. That movement is only about 7-29% of ‖Δ‖ in norm. The two outliers are:
  - yor: 12.2% restored, group code move 0.067;
  - sun: 10.4% restored, group code move 0.053.

  Read: the language features carry damage roughly in proportion to their share of the perturbation, and no more.
- Whole-residual restoration varies from 25% (por, fra) to 57% (tam) across languages. It is higher for high-FVU, high-fertility, non-Latin languages (ρ = +0.73 with FVU, −0.65 with E_FP) **[new]**. So there *is* language-dependent structure in the restorable damage. Our current probes do not tell us what it is.

### Extra analysis

This is proposal E3, unchanged:
- FP and INT4 L12 caches on FLORES dev (≈0.5 GPU-h);
- ridge-fitted global and per-language mean-shift and rank-k maps, k ∈ {1, 2, 8, 64};
- evaluation on devtest with a new "add vector / low-rank map" edit kind (≈2 GPU-h; 1-2 days of code).

Add a CPU step: principal angles between each language's top-k damage subspace and (a) the span of its K64 decoder rows, against (b) the spans of its matched controls. If #1's G2 is built first, its span-projection edit kind covers part of the code.

### Prediction

Per-language rank-2 recovers 10-20% of the INT4 gap, at least 3 points more than global rank-2. Principal-angle overlap with the K64 span is not above matched controls.

### Falsifier

- Per-language ≤ global: no language-conditional structure at L12.
- Overlap with K64 above controls: the damage *is* aligned with language features. That would contradict the current C2 title, "do not carry its damage".

### Null risk

Medium. Corrections at a single layer may recover little. Overfitting needs the dev/devtest split.

### Why it matters

The multilingual-quantization literature has no causal mechanism for language-unequal damage (sibling note, Q1). LCD's "effectively one-dimensional" subspace for Arabic and Japanese is the strongest adversarial reading of our C2.

---

## 3. Why does 4-bit quantization make some languages' features *less* necessary? (rank 3)

**Sharp question.** Under 4-bit quantization, removing a language's features hurts *less* in por, sun, eng (and pol) but *more* in zho, lao, kor, amh and ukr. Is this a stable language property, and does it reflect the quantized model already confusing a language with a close sibling?

### Evidence

- E1 (`out/srw/e1_amplification/gptq_int4/language_level.csv`): Holm-significant decreases in eng, por and sun; pol is −0.021, not significant.
- **[new] The decrease comes from the group's own harm falling, not from rising control harm.**
  - sun: group harm 0.972 → 0.889 (Δ = −0.082); control harm +0.009.
  - por: group harm 1.031 → 0.951 (Δ = −0.080); control harm +0.002.
  - Control harm rises slightly in every language (+0.000 to +0.014).
- **[new] The per-language pattern reproduces across quantizers on disjoint sentences.** I computed dE from FP on one half of the sentences and INT4 on the other, swapping halves between arms (200 random splits). Cross-arm ρ is 0.77 [0.57, 0.90] for GPTQ vs matched RTN and 0.62 [0.41, 0.78] for GPTQ vs legacy RTN. At INT6 the pattern does not appear at all (ρ ≈ −0.1 with INT4 on full data).
  - Caveat: the same control features are used in every arm.
  - por decreases under all three quantizers (A13 ratios 0.95 / 0.66 / 0.92).
- **[new] What it is not explained by:**
  - group activation shrinkage at INT4 (ρ = −0.13 between dE and the group's ‖Δ‖ ratio INT4/FP; sun 0.994, por 0.985);
  - the per-language loss gap (ρ = −0.01);
  - tokens per sentence (ρ = +0.11);
  - GPTQ calibration coverage, since matched RTN uses no calibration and shows the same pattern.
- **[new] A Latin-script tilt.** All four lowest-dE languages are Latin-script. Latin vs non-Latin median log-ratio is 0.02 vs 0.30 (permutation p = 0.008 for GPTQ, 0.015 for matched RTN). The dE difference itself is not significant (p = 0.14). The ratio difference is confounded with the tiny FP effects of the Indic and Thai unique-script languages.

### Hypothesis

**"Sibling fallback."** Ablation pushes the model toward a close high-resource sibling (por → spa, sun → ind/jav). At INT4 the unedited model already discriminates siblings less well, so losing the language's features costs less. eng has no obvious sibling, which already strains this hypothesis.

### Extra analysis

GPU ≈1-2 h, added to the approved output-language-switching job (Task 5):
- Include por, sun, eng, pol, spa, ind and the strongest increasers (zho, kor, lao, ukr).
- Conditions: FP and INT4 × {unedited, K64-ablated}.
- Greedy decoding of 32-48 tokens, language ID with GlotLID or fastText.
- Measure the sibling-switch rate.

On CPU, nothing more beyond what is above. Off-target harm on sibling text (the por group on spa text) is not saved; the panel only covers eng and hin text.

### Prediction

1. Decreasing languages show a higher sibling-switch rate under FP ablation than increasing languages.
2. The unedited INT4 model has a higher sibling-confusion rate than FP, specifically for the decreasing languages.
3. Across languages, dE correlates with the INT4 rise in unedited sibling confusion at ρ ≤ −0.4.

### Falsifier

Switch rates do not differ between decreasing and increasing languages, or eng behaves like por. Then report the pattern as reproducible heterogeneity without a mechanism.

### Null risk

High. Only 3-4 decreasing languages, an ad hoc hypothesis, and loss is a confounded metric under switching (2604.05090 per the audit; the sibling note flags that this framing is unverified).

### Why it matters (moderately)

The multilingual-quantization literature lists "language confusion" and "quantization sometimes helps" among unexplained effects (sibling note, Q2). Our version is a causal, cross-quantizer-reproducible instance, but it is a side question, not the headline.

---

## 4. The BOS / attention-sink position in restoration (rank 4)

**Sharp question.** How much of the 4-bit loss gap that remains after restoring the whole layer-12 residual comes from the BOS position, which none of our patches restore?

### Evidence

- Every patch acts only on `valid` positions, and these are "never BOS under `mask`" (`scripts/g0/phase1_lib.py`, `make_batches`). So "whole residual 41%" means "all content positions". The BOS row stays quantized, and every later token attends to it.
- Gemma-2 depends heavily on BOS: perplexity 458 → 16, INT6 survival 51% → 98% (COMPLETE_FINDINGS §2).
- In Gemma-2, massive activations sit at BOS (Owen et al. 2503.22329, per the audit).
- IntactKV (2403.01241) keeps pivot tokens lossless to help quantization.

### Extra analysis

GPU ≈1-1.5 h plus half a day of code: cache the FP BOS row at L12 and add BOS-only and BOS+content patches. Reduced preset, GPTQ INT4.

### Prediction

BOS-only recovers < 5% of the gap, and BOS+content adds ≤ 5 points to the 41%. Reason: weight-only GPTQ and an early-formed sink should leave the BOS representation nearly intact.

### Falsifier

BOS-only ≥ 10%. Then sink damage is a major, previously hidden component. That would be a strong bridge between our C3 (BOS) and C2 (restoration), and relevant to the quantization community.

### Null risk

High that the effect is small. A small result still tightens the 41% figure, but it is a sentence, not a paper.

---

## 5. Depth: where is restorable damage added? (rank 5, mostly confirmatory)

**Sharp question.** As the restored layer moves L6 → L12 → L18, does the restored share rise (damage added after the patch layer shrinks)? And does the SAE-code vs residual gap of #1 persist at every depth?

### Evidence

- Restoring the whole residual at L12 recovers 41% (GPTQ) or 39% (legacy). At legacy INT5 it recovers 30% while SAE codes recover 0%.
- Intervention transfer shows a context part larger than the weights part at INT4 for the median language (A14). On its own that count is not decisive (D-094).

### Analysis

Residual restoration at L6 and L18 is already on the approved queue. Adding the #1 geometry at those layers costs about +1 h.

### Prediction

Restored share L6 < L12 < L18. The SAE-feature share stays well below the residual share at every layer.

### Why weak alone

The residual curve replicates the coarse picture of Chang et al. 2506.12044 and QEP 2504.09629 (per the audit). The new part is only the SAE-faithfulness-by-depth curve, i.e. #1.

---

## 6. Per-language heterogeneity: fertility, script, FP effect size (rank 6, weak)

**Sharp question.** Do tokenizer fertility, script or full-precision effect size predict which languages' feature dependence changes under 4-bit, and why does E_FP span three orders of magnitude (ben 0.010, zho 7.58)?

### Evidence [new unless marked]

- E_FP correlates with how much the group writes into the residual at FP (ρ = +0.60 with ‖group‖/‖x‖), not with fertility (ρ = −0.16).
- Unique-script Indic and Thai languages have tiny E_FP (ben 0.010, tam 0.028, tel 0.028, kan 0.034, tha 0.046; A4). But unique-script amh (1.02) and lao (1.92) are large, so "a unique script makes the features redundant" fails as a rule.
- zho's 7.6 may reflect Han script shared with jpn. This is a hypothesis we cannot check from saved data.
- dE vs fertility: ρ = +0.11. The GPTQ INT4 loss gap vs fertility: ρ = −0.27. High-fertility languages are *not* more damaged per token under our balanced-calibration GPTQ.
- FVU, fertility and residual norm are collinear (|ρ| ≥ 0.97).

### Analysis

CPU only: the pre-registered predictor table of proposal E8, with split-half denominators.

### Prediction

No predictor beyond E_FP and the script-tilt of #3 survives correction.

### Why weak

n = 27, collinear predictors, and a likely null. It has defensive value as the table reviewers will ask for. Fertility × quantization is untested in the literature (sibling note), but a null at n = 27 says little.

---

## How the candidates fit together

#1 is the question. Its G2 job also produces #2's simplest arm (K64-span projection vs control spans). #5 is #1 at other layers. #4 is one extra edit kind in the same job. #3 rides on the already-approved output-language job, and #6 is an appendix table. One restoration-geometry job set therefore covers #1, #2 (partly), #4 and #5:
- ≈ 5-6 GPU-h in total;
- 2-3 days of code, using the existing `phase1_func_run.py` config machinery and its test culture.

It fits before 11 Jan with margin, after the approved hardening runs (GPTQ seeds, NOISE4).

**Paper framing if #1 comes out as predicted.** "Language-selective SAE features stay causally used under GPTQ (C1, a replication plus extension). But SAE codes cannot localize the damage: JumpReLU codes move more than the residual they encode, and the error term cancels them, most of all for poorly reconstructed languages. Only whole-state restoration repairs (C2'). A protocol correction (BOS, C3) shows how fragile SAE-based audits of quantized Gemma are."

**If #1 is falsified** (per-token cos ≈ 0), fall back to the current C2 wording, with the "error term" sentence corrected as above.

## Reproduction notes for the [new] numbers

- **Norms.** `stats[f"{lang}|{name}"]` with name ∈ {`rescue_all`, `rescue_error`, `rescue_full`, `rescue_K64@{lang}`, `zero_K64@{lang}`, `ctrl{i}_K64@{lang}`}. Each entry has `sum_norm_ratio` (sum over tokens of ‖x′ − x‖/‖x‖), `sum_active` and `rows` (the number of tokens). Divide `sum_norm_ratio` by `rows`.
- **Implied cosine.** (f² − a² − e²)/(2ae) on those means.
- **Per-sentence interaction.** From `items[f"{lang}|{name}"]["nll"]` vs `items[f"{lang}|none"]`, with FP `none` taken from `gptq_eval/func_lm_eval_FP.pt`.
- **Loading.** Use `~/.venvs/anlp-torch/bin/python` (the system python has no torch or scipy).
- **Disjoint-half cross-arm ρ.** From `out/srw/e1_amplification/{gptq,rtnm,legacy}_int4/sentences.csv` (`e_fp` and `e_q` weighted by `ntok`), FP on half A and INT4 on half B, swapped between arms, 200 random splits.
