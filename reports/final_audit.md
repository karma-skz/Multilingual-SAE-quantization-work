# Final-Submission Audit: the Duan (2026) gap, the proposed novelties, and what was built

*2026-10-20. Sources: Duan, arXiv:2606.03002v2 (full text incl. appendices); this repo at `e4dee77`.*

## TL;DR

1. The pasted audit's diagnosis is **mostly wrong**. Token budget, zero-inflated Pearson and context
   length cannot by themselves move our INT7 survival from ~98% to Duan's 81%. Duan's own appendix
   shows this (details below). The new runner can therefore *test* the 80–85% / 50–60% bands, but
   we should **not expect to hit them** by scaling tokens, and we must not swap metrics until we
   do. That would be p-hacking toward a reference number.
2. The more likely explanation is a **protocol difference in Duan's pipeline**: TransformerLens
   weights rather than HF, possibly a different tensor layout for "per-output-channel", and possibly
   missing BOS tokens. Their FP chunked perplexity is 458, and INT7 *improves* perplexity by 5.7%;
   both are red flags. The runner has an ablation for each of these.
3. Novelty: **#2 (RTN vs. pruning Jaccard) is already in Duan (Table 4: J = 0.79, ρ = 0.98)**.
   #1 is confounded as designed (fixed with a within-Gemma gate ablation). #3 is incremental.
   #4 has the most novelty, but only in a "restore damaged features" form. The strongest
   project-specific contribution is still the language-selective analysis, and it has fixable
   design flaws (§4).

---

## 1. Checking the four claimed root causes

| Claim in the pasted audit | Verdict | Evidence |
|---|---|---|
| (1) 2,048 tokens vs. 500k tokens explains 98% vs. 81% | **Mostly no** | Duan Table B.2 (Pythia INT6): survival is 60.7% / 62.8% / 62.4% at 50k / 100k / 200k tokens, which is flat. The budget changes *which* features count as active (we had 10,436; Duan had 7,144). Duan's fragility model gives rarity a positive coefficient, so the extra rare features may inflate our rate by a few points. Not by 17. |
| (2) Zero-inflated Pearson creates the ceiling, and more tokens remove it | **Arithmetic right, conclusion wrong** | r = 0.923 for the [2, 1.5, 3] example is correct. But at a fixed firing rate, all-token Pearson on a sparse feature tends to the uncentered cosine over firing tokens, *independent of N*. We measured r = 0.9232 / 0.9233 / 0.9233 at N = 2k / 50k / 500k (`tests/test_survival_metrics.py::test_all_token_pearson_does_not_depend_on_token_budget`). Duan uses this exact metric, so it cannot explain a gap between us and Duan. |
| (3) Sliding window W=2048 is needed; we used isolated chunks | **No** | Duan's *feature* analysis is chunked, L = 256 (Sec. 3.5, App. D: the sliding window is "used only to test whether perplexity trends are robust"). Our demo also used L = 256. So the 51.3% INT6 figure is a chunked number. Our paper's line 75 ("51.3% survive INT6 under sliding-window evaluation") misreads Duan and should be corrected. |
| (4) The ceiling caused the null H1/H3 results | **Partly** | A ceiling is real (96% vs. 99%). But the bigger problems are the design flaws in §4: n = 135, mismatched token sets, and no matching on peak activation. |

### What more plausibly explains the gap (each is now a runner flag)

| Hypothesis | Why it is plausible | How to test |
|---|---|---|
| **Quantization granularity / layout** | Duan quantizes TransformerLens tensors. TL stores `W_Q` as `[n_heads, d_model, d_head]` and MLP `W_in` as `[d_model, d_mlp]`, i.e. input-major. A per-"row" amax applied to TL layout is a **per-input-channel** scale, which is much coarser when a few residual dimensions carry outlier weights. At INT8, Duan's median r is 0.971 (App. D.2) and ours is 0.9999: 1 − r differs by ~300× under the *same nominal scheme*. | `--granularities per_output_channel,per_input_channel,per_tensor` → `tab_reconciliation.tex` |
| **No BOS / weak FP baseline** | Duan's FP chunked PPL is **458.5** and sliding PPL is **46.4** on WikiText-2. Gemma degrades badly without BOS, and the standard HF sliding-window recipe drops BOS after the first window. A model running off-distribution is plausibly more fragile, and "INT7 improves PPL" is itself a symptom. | `--bos none` (tag `gemma-2-2b_nobos`). The runner also logs our FP PPL under Duan's chunked L = 256 protocol, for direct comparison with 458. |
| TL weight processing (LN folding, centering) | Folding RMSNorm gains into `W_Q/K/V/in` rescales input columns before rounding, which changes every per-channel grid | Not implemented (would need TL). Mention as a limitation. |
| Precision | Duan labels the baseline "FP16". Gemma-2 in fp16 can overflow. | `--model_dtype float16` |

Our pipeline (HF bf16, BOS prepended, BOS excluded from scoring, eager attention so Gemma-2's
logit soft-capping is applied) is arguably *more* faithful than Duan's. **The defensible framing
for the paper is: "we replicate the qualitative curve; absolute survival rates are highly
protocol-sensitive, and we isolate which protocol choice drives the difference."** That is itself a
publishable, watertight finding, and better than forcing a match.

### Other issues found in the existing codebase and paper

- **RQ1 is underpowered by construction.** `run_phase1_survival_quintile_matching.py` reads only
  `top5_selective_feature_ids`, i.e. 27 × 5 = 135 of the 1,996 selective features. That gives
  power to detect only very large gaps.
- **Selective and universal features are scored on different token sets.** Selective features use
  1,500 peak-language tokens; matched universal features use all 27 × 1,500 pooled tokens. The r
  values are not comparable.
- **Matching on firing rate alone is insufficient.** Duan finds *peak activation* is the strongest
  marginal predictor of survival (quartile survival 5% → 92%), and survival is predictable at
  AUC 0.97. A selective-vs-universal contrast must match on peak activation too, or include it as
  a covariate. Otherwise any gap is confounded by signal strength.
- Paper Table 1 caption says 2,048 tokens, but `progress_log.md` says 3,000. The JSON confirms 2,048.
- `rtn_fake_quantize` rounded in bf16, where the grid spacing near ±127 is 0.5. It is now fp32
  internally. This changes no default semantics (a test asserts equality with the old code in fp32).

## 2. Novelty assessment of the four proposed extensions

| Idea | Novel? | Main problem | What was done |
|---|---|---|---|
| **1. Llama-3.2-1B TopK vs. Gemma JumpReLU** | Partly. Duan covers Pythia (standard SAE) and Gemma (JumpReLU); we know of no quantization study of TopK SAEs. | (a) Confounded: model, SAE training data, depth (12/26 vs. 12/16), hook site (post vs. pre) *and* gate all change. (b) The premise "JumpReLU has a threshold-crossing cliff" contradicts Duan, who finds survival is *graded* with 0% damaged at INT6. TopK may be *more* fragile, because any change in other features' ranks can push a feature across the k-th boundary. | Llama loader + `resid_pre` capture. Added a **within-Gemma gate ablation** (`--topk_gate_k 82`: same encoder, TopK gate) that changes *only* the gate. Report Jaccard (on/off fidelity) next to r. |
| **2. RTN vs. Wanda, Jaccard of damaged sets** | **No, as stated.** Duan Table 4 already reports RTN-INT6 vs. matched magnitude pruning: J = 0.79–0.86, Spearman 0.98. | Fixed 40%/50% sparsity is not perplexity-matched to INT6, and raw Jaccard grows mechanically with set size. | Wanda (sequential, per-row) + magnitude. Overlap reports J alongside the **independence null J₀ and a hypergeometric p**, for every RTN × pruning pair, plus ΔPPL, so the matched pair can be read off. The novel part is *Wanda* (activation-aware) and, below, *language-selective* features. |
| **3. Layers 3 / 12 / 20** | Modest. Duan ran a layer check on Pythia only. | Error accumulates with depth, so raw survival will fall with depth trivially. The "surface script → bottleneck → logits" story is a hypothesis to test, not a given. | `--layers 3,12,20` (Gemma Scope 16k, L0 closest to ~100). Interpret only *within-layer* selective-vs-universal contrasts. |
| **4. Causal ablation** | Ablating language features → CE is Deng et al. (2025) RQ3. **Restoration is new**: Duan names causal validation as future work. | Ablating top-50 features in FP and comparing to INT6 loss compares two different perturbations. | Not built yet (follow-up). Design: in the INT6 model at L12, splice in `W_decᵀ(f_FP − f_INT6)` for the non-survived features and measure the fraction of ΔCE recovered per language, against random rate-and-peak-matched feature sets. |

## 3. What was built (Tasks 1–5)

| Task | Files | Notes |
|---|---|---|
| 1 Metrics | `src/survival.py` | `active_conditioned_pearson` (NaN if < 10 union tokens), `jaccard_firing_overlap`, `nonsurvived_set_overlap` (J, J₀, hypergeometric p, Spearman), `survival_summary` (Duan's 3 bands). `pearson_corr_per_feature` is unchanged. |
| — Streaming | `src/feature_stats.py` | Eight float64 sufficient statistics per feature give every metric exactly, so 500k tokens fit in memory. Tested against the dense functions. |
| 2 Replication | `scripts/run_phase0_formal_replication.py` | Chunked (L = 256, Duan's protocol) **and** sliding (W = 2048 / S = 512) on one shared FP baseline. `--target_tokens` (default 50k; `--corpus_split test+train` for 500k). Token-budget checkpoints within one run. FP PPL and ΔPPL. Duan reference deltas. A final **FP-vs-FP null after the whole sweep** proves weight restore. SAE FVU / L0 self-check. |
| 3 Llama | `src/sae_models.py` (`TopKSAE.from_pretrained`, `TopKGateView`), `src/pipeline.py` (`ResidualPreCapture`) | Parses the SAELens `cfg.json` + safetensors directly (W_enc [2048, 14336], bf16). Refuses configs it would mis-encode. Uses the `unsloth/Llama-3.2-1B` mirror (ungated). |
| 4 Wanda | `src/pruning.py` | S_ij = \|W_ij\|·‖X_j‖₂, per output row, sequential layer-wise calibration as in the Wanda reference code (or `--wanda_one_shot`). Calibration uses the WikiText-2 *validation* split, disjoint from evaluation (enforced). Same CPU-staged restore as RTN. |
| 5 Aggregator | `scripts/generate_master_results.py` | `generate_final_results()` → `reports/final_submission_results.json` + `paper/tables/tab_{phase0_replication,reconciliation,cross_model,pruning_overlap,token_budget,layers}.tex`. The mid-submission aggregation is unchanged. |
| Tests | `tests/` | 26 tests: metric correctness, streaming = dense, budget-invariance, RTN backward compatibility, exact weight restore, Wanda sparsity, window coverage, plus an **end-to-end runner smoke test on tiny random Gemma-2 and Llama models**. |
| Cluster | `scripts/slurm/phase0_final.sbatch` | Main run, 500k-token run, no-BOS ablation, Llama, then the aggregator. |

**Not yet run:** no GPU is available locally, so no real-model numbers exist yet. The tables fill in
after `sbatch scripts/slurm/phase0_final.sbatch`.

### Caveats to state in the paper
- Gemma Scope SAEs were trained at context 1024, and the Llama SAE at 512. Sliding W = 2048 puts
  positions beyond the SAEs' training context, so the chunked results are primary.
- Active-conditioned r and Jaccard are *different estimands*, not corrected versions of Duan's
  c_j. Report them as complementary views (magnitude-on-firing vs. on/off fidelity). Never compare
  their rates to Duan's bands.
- The TopK-gate view of the Gemma encoder is an untrained probe, not an SAE.

## 4. Recommended priority for the 11 days left (deadline 31 Oct)

1. **Run the sbatch job** (~1–2 GPU-h). Rewrite Table 1 / §Results from `tab_phase0_replication` +
   `tab_reconciliation`, and fix line 75.
2. **Fix RQ1/RQ2 on the language panel**: all 1,996 selective features; score selective and
   universal features on the *same* tokens; match on firing rate **and** peak activation; raise to
   ≥10k tokens/language; report c_j, active-conditioned r and Jaccard. This is the paper's own
   claim and its weakest point.
3. Wanda and Llama results as extensions (already wired).
4. Restoration patching (idea 4) if time permits. It is the most novel causal result.
5. Per the guidelines: Limitations / Future Work must sit in their own section just before the
   references, with **no results** in it. Anything placed there is treated as future work.
