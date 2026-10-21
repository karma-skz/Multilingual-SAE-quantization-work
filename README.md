# Does Compression Forget Language?
### Language-Specific Feature Survival Under Quantization and Pruning in Multilingual LLMs

![Course](https://img.shields.io/badge/ANLP-Monsoon%202026-1f4e79)
![Institution](https://img.shields.io/badge/IIIT-Hyderabad-8a1538)
![Python](https://img.shields.io/badge/python-3.10%2B-3776ab)
![PyTorch](https://img.shields.io/badge/PyTorch-HF%20transformers-ee4c2c)
![Tests](https://img.shields.io/badge/tests-51%20passing%20(CPU)-2e7d32)

**Team Always Late:** Hemang Joshi · Eashaan Thakur · Shardul Joshi · Nikhita Ravi
**Course:** Advanced Natural Language Processing (Monsoon 2026), IIIT Hyderabad
**Code:** <https://github.com/TH4KUR/always-late> · **Paper:** [`paper/main.tex`](paper/main.tex) (ACL format; compiled PDF in the submission archive)

---

## Abstract

Post-training compression degrades low-resource and non-Latin-script languages disproportionately, and recent audits show that sparse-autoencoder (SAE) features can be damaged even when perplexity looks unaffected. We ask whether compression damages **language-selective** SAE features more than other features, using Gemma-2-2B with Gemma Scope SAEs, a token-budget-equalized 27-language FLORES-200 panel, round-to-nearest (RTN) quantization from INT8 to INT4, and Wanda and magnitude pruning.

We first resolve a large discrepancy with the reference audit of Duan (2026). With the per-output-channel scheme it specifies, 97.2% of active layer-12 features survive INT6, against its reported 51.3%. Survival is governed by the quantization **axis**: per-input-channel scaling gives 58.1% and per-tensor scaling 15.4% at the same bit-width. That axis is what a row-wise scale computes on TransformerLens's input-major weight layout. A larger token budget does not close the gap.

At matched perplexity, quantization and Wanda pruning fail on nearly nested feature sets (Jaccard 0.70 vs. 0.32 expected by chance; damage-rank Spearman 0.95). Llama-3.2-1B with a TopK SAE shows the same graded decline but greater fragility (87.8% survival at INT6).

A causal restoration test splices the full-precision values of damaged layer-12 features back into the INT6 model. It recovers a small but significant share of the cross-entropy increase on low-resource languages (+3.0 points over matched controls). Restoring the entire layer-12 residual recovers only 27%, so most INT6 loss arises in later blocks.

Contrary to our hypothesis, across 1,953 matched pairs on 27 languages, language-selective features are **not** more fragile than universal features matched on firing rate and peak activation and scored on the same tokens. They survive slightly more often at INT6 (95.6% vs. 93.7%; exact McNemar p = 0.005, Holm-adjusted p = 0.015), indistinguishably at INT7, and markedly more often at INT5–INT4. The paired gap does not differ by resource tier.

---

## Research questions and answers

| | Question | Answer |
|---|---|---|
| **RQ0** | Does the feature-survival instrument replicate Duan (2026), and why did our mid-term numbers disagree? | The gap comes from the **quantization axis**, not a broken quantizer. The reconciliation is partial (see below). |
| **RQ1** | Are language-selective features more fragile than matched universal features? | **No.** They are equally or *more* robust. H1 (INT7) is not significant; H2 (INT6) is significant in the *opposite* direction. |
| **RQ2** | Does that gap depend on resource tier? | **No** (H3, p = 0.81). Low-resource text lowers survival for *both* feature types. |
| **RQ3** | Do damaged features matter causally? | **A little.** Restoring them recovers +1.6 points of INT6 loss over controls overall and +3.0 points on low-resource languages. Most loss arises after layer 12. |

---

## Key findings

All numbers below come from `reports/*.json` (Gemma-2-2B, Gemma Scope 16k layer-12 SAE, 50k WikiText-2 tokens, chunked L = 256 with BOS, unless stated otherwise). Survival is the share of FP-active features whose all-token Pearson correlation c<sub>j</sub> > 0.9 (Duan's metric).

### 1. Resolving the Duan (2026) discrepancy: quantization axis

At mid-term we reported ~97–99% survival at INT7/INT6, while Duan reported 81.3% and 51.3%. The final runs show that the quantizer was working. It was a *different, milder* quantizer than the one Duan's numbers imply:

| Bits | Duan (2026) | Per-output-channel (Duan's Eq. 2, HF layout) | Per-input-channel (row-wise scale on TransformerLens layout) | Per-tensor |
|---|---|---|---|---|
| INT8 | 99.1 | 100.0 | 99.8 | 88.5 |
| INT7 | 81.3 | 100.0 | 93.8 | 47.2 |
| INT6 | 51.3 | **97.2** | **58.1** | **15.4** |
| INT5 | 27.7 | 71.5 | 25.7 | 4.1 |
| INT4 | 12.4 | 28.5 | 10.3 | 0.2 |

- **The axis alone moves INT6 survival by 39 points.** Per-input-channel scaling comes within ~2 points of Duan's numbers at INT5 and INT4 and within 7 at INT6, but INT7 stays 12.6 points higher. This is a **partial, inferential** reconciliation: we did not run Duan's code.
- **Token budget is not the cause.** In nested prefixes of one run, INT6 survival *rises* from 88.7% (2,048 tokens) to 97.2% (50,000 tokens), because small budgets admit rare, noisily estimated features.
- **Our baseline is healthy.** Full-precision chunked perplexity is 15.98, against Duan's 458.5, and no RTN condition improves perplexity at INT7 (Duan reports −5.65%). A missing BOS token is one candidate explanation for their baseline. We did not test it.
- **The metric choice matters.** At INT6, 97.2% of features survive by c<sub>j</sub>, but only 46.1% survive by active-conditioned Pearson, and the median firing-set Jaccard is 0.865.

### 2. Quantization vs. pruning: one shared vulnerability ordering

| Condition | ΔPPL | Survived | Non-survived set overlap with RTN INT6 |
|---|---|---|---|
| RTN INT6 (per-output) | +1.4% | 97.2% | all 256 non-survived features also fail under Wanda 40% / 50% |
| Magnitude 16.25% (Duan's INT6-matched sparsity) | +5.1% | 82.7% | J = 0.16 vs. J₀ = 0.02; ρ = 0.96 |
| Wanda 40% | +12.6% | 41.1% | J = 0.05 vs. J₀ = 0.03; ρ = 0.96 |
| Wanda 50% | +33.8% | 22.6% | J = 0.04 vs. J₀ = 0.03; ρ = 0.95 |

The informative comparison is at **matched perplexity**. Per-input-channel INT6 (ΔPPL +13.0%) and Wanda 40% (+12.6%) fail on 3,858 and 5,419 features respectively. **3,825 of the 3,858 (99.1%) are shared**: J = 0.70 against J₀ = 0.32 for independent sets of the same size (hypergeometric p < 10⁻³), damage-score Spearman ρ = 0.95. Across all 36 pairs of pruning with non-collapsed RTN conditions, ρ ∈ [0.89, 0.97]. This extends Duan's magnitude-pruning result to activation-aware Wanda.

### 3. Cross-model and cross-gate

| Bits | Gemma-2-2B, JumpReLU | Gemma, same encoder through TopK(k = 82) | Llama-3.2-1B, FaithfulSAE TopK (k = 48) |
|---|---|---|---|
| INT8 | 100.0 | 100.0 | 99.7 |
| INT7 | 100.0 | 99.9 | 96.7 |
| INT6 | 97.2 | 95.7 | 87.8 |
| INT5 | 71.5 | 68.5 | 57.5 |
| INT4 | 28.5 | 28.0 | 11.3 |

- **Swapping only the gate changes little**, so gating is not what makes features fragile.
- **Llama is more fragile**, but model, SAE training data and relative depth (read-out after 12 of 16 blocks vs. 13 of 26) all differ, so that contrast is descriptive.
- **Depth is non-monotone:** at INT4, layer 3 keeps 59.8% of features, layer 12 28.5%, and layer 20 35.1%.

### 4. Causal restoration (RQ3), RTN INT6, 27 FLORES languages

We patch the INT6 model at layer 12 with `x_q + Σ_{j∈S} (f_FP − f_q)_j · W_dec[j]` and report the share of the INT6 cross-entropy increase recovered (95% bootstrap CIs):

| Patched set | FLORES pooled | Low-resource tier |
|---|---|---|
| Entire layer-12 residual (ceiling) | 27.4% [23.6, 31.0] | 26.2% [21.0, 31.4] |
| 256 non-survived features | 1.6% [−0.7, 3.9] | 2.5% [−0.7, 5.8] |
| … minus rate/peak-matched controls | **+1.6 pts, p = 0.03** | **+3.0 pts [0.6, 5.5], p = 0.007** |
| … minus damage-energy-matched controls | +1.2 pts, p = 0.075 | **+2.7 pts [0.7, 4.7], p = 0.002** |
| Each language's own selective features (vs. random) | −1.2 pts, p = 0.89 | — |

- **Most INT6 loss arises after layer 12.** Even restoring the whole layer-12 residual recovers only about a quarter of the loss.
- **The ceiling check passes.** With only blocks 0–12 quantized (`--quant_scope upto_layer`), restoring the full residual recovers exactly **100% in every language**, which validates the patch. That scope produces 23.5% of the full-model loss increase, consistent with the 27% ceiling.
- **Per-language ceilings are noisy.** Full-residual recovery ranges from −6% (Yoruba) to 68% (Kannada, CI [46, 95]). Individual languages have wide intervals and are not interpreted separately.
- **The tier effects survive correction.** Both low-tier results remain significant after Holm correction across the three tiers.

### 5. Matched selective-vs-universal survival (RQ1, RQ2)

There are 1,953 pairs: every active selective feature is matched to a distinct universal feature by nearest neighbour on (log firing rate, log peak activation). Both members of a pair are scored on the selective feature's peak-language FLORES `devtest` tokens (10k per language). After matching, the standardized mean differences are 0.24 for log rate and 0.01 for log peak.

| Bits | Selective survived | Matched universal survived | Discordant pairs (sel-only / univ-only) | Exact McNemar p | Covariate-adjusted OR |
|---|---|---|---|---|---|
| INT7 (H1) | 99.9% | 99.8% | 3 / 1 | 0.63 (Holm 1.0) | 3.75 (p = 0.37) |
| INT6 (H2) | **95.6%** | **93.7%** | 101 / 64 | **0.005 (Holm 0.015)** | 1.38 (p = 0.084) |
| INT5 | 70.7% | 57.8% | 456 / 205 | < 10⁻²² | 2.08 (p < 10⁻¹²) |
| INT4 | 24.8% | 14.7% | 333 / 136 | < 10⁻¹⁹ | 2.17 (p < 10⁻⁹) |

- **Selective features are not more fragile.** H2 rejects equal survival, but in the direction *opposite* to our hypothesis. The paired Wilcoxon on c<sub>j</sub>, firing-set Jaccard and active-conditioned Pearson all agree.
- **The INT6 effect is small.** It is not significant once firing rate, peak and mean activation are adjusted for (OR 1.38, p = 0.084). The advantage is robust at INT5–INT4.
- **RQ2 / H3 is not supported** (low-minus-high median paired gap +0.002, script-stratified permutation p = 0.81). The paired gap is positive in 26 of 27 languages.
- **Absolute survival does fall on low-resource text, for both feature types:**

  | INT6 survival | Selective | Matched universal |
  |---|---|---|
  | High-resource | 97.1% | 97.1% |
  | Mid-resource | 97.9% | 95.6% |
  | Low-resource | 93.6% | 90.5% |

  Because both members of a pair are scored on the same tokens, lower survival on low-resource text is a property of that text's activations, not of language selectivity.

**Takeaway.** Our hypothesized chain *compression → feature damage → selective-representation loss → disproportionate degradation* breaks at the second link. What remains is uniform, text-driven damage plus loss introduced after layer 12.

---

## Method in brief

- **Instrument (Duan, 2026).** A frozen SAE reads the residual stream of full-precision and compressed models on identical tokens. The per-feature survival score is the all-token Pearson c<sub>j</sub>, with bands survived > 0.9 ≥ degraded ≥ 0.5 > damaged. A feature is active if its FP firing rate exceeds 10⁻³. We also report active-conditioned Pearson (magnitude fidelity on firing tokens) and firing-set Jaccard (on/off fidelity). All statistics stream in float64 (`src/feature_stats.py`).
- **Compression.** RTN fake-quantization of all 182 attention/MLP projections (112 for Llama) at three scale axes, rounded in fp32 (`src/rtn_quant.py`). Magnitude and sequential Wanda pruning (`src/pruning.py`), calibrated on the WikiText-2 validation split, disjoint from evaluation. Weights are staged on CPU and restored after each condition; an FP-vs-FP rerun after the full sweep gives c<sub>j</sub> = 1 exactly.
- **Selectivity.** S(j) = max<sub>ℓ</sub> r<sub>ℓ</sub>(j) / mean<sub>ℓ</sub> r<sub>ℓ</sub>(j) (Deng et al., 2025) on token-budget-equalized FLORES `dev`. A feature also needs ≥ 50 firings on its peak language and S(j) above the 95th percentile of a 50-permutation label null (τ = 3.0).
- **Statistics.** Exact McNemar for H1/H2; a script-stratified, language-level permutation test for H3; Holm across H1–H3. A covariate-adjusted logistic regression serves as a robustness check (`src/matched_survival.py`).

## Limitations and known issues

- **Simulated RTN only.** Deployment quantizers (GPTQ, AWQ, NF4) and activation or KV-cache quantization may behave differently. The study covers two models, using residual-stream SAEs released by others.
- **The reconciliation with Duan is inferential.** The layout explanation is consistent with Duan's numbers but unconfirmed, and the INT7 gap is not explained. The role of their baseline (including BOS handling) is untested.
- **Mandarin alias artifact.** `src/data_utils.PANEL_27` contains `cmn_Hans` as an alias of `zho_Hans`. The selectivity re-tagging behind the matched analysis iterated over the dict keys, giving 28 "languages" with Mandarin counted twice. That double-weights Mandarin in the selectivity denominator and the permutation null, and yields 1,966 tagged features instead of 1,996. The paired comparison itself remains valid, because each pair is evaluated on identical tokens, but the exact selective set should be confirmed. The bug is fixed: `PANEL_LANGS` and `canonical_languages`, and the survival script refuses an aliased report. The fix landed in commit `ede9a3d`, and **the latest cluster rerun still used the old code**, so the corrected re-tagging is still outstanding.
- **Context-length bounds.** Feature analyses use short chunks (L = 256 for Gemma, 512 for Llama) where the SAEs reconstruct well (fraction of variance unexplained, FVU, ≈ 0.20–0.27). With a 2,048-token sliding window, the layer-12 and layer-20 Gemma Scope SAEs reconstruct worse than predicting the mean (FVU 1.34 and 2.95), because scored positions lie beyond their 1,024-token training context. Those read-outs are excluded from every table, and the runner logs FVU so this is caught automatically.
- **Other limits.** Selectivity is FLORES-only (one parallel news-style domain), and resource tiers are coarse proxies. Restoration effects are small (ΔCE ≈ 0.02 nats/token) and tested at layer 12 only. The covariate-adjusted model shows near-separation, so its odds ratios are approximate.

---

## Repository layout

```
always-late/
├── src/
│   ├── pipeline.py            # HF model loading, resid_post / resid_pre hooks
│   ├── sae_models.py          # JumpReLU (Gemma Scope) + TopK (SAELens/FaithfulSAE) loaders, TopK-gate view
│   ├── rtn_quant.py           # RTN fake-quant: per-output/input-channel, per-tensor, per-group; CPU-staged restore
│   ├── pruning.py             # magnitude + sequential Wanda pruning
│   ├── feature_stats.py       # streaming float64 survival statistics
│   ├── survival.py            # Pearson / active-conditioned Pearson / Jaccard, overlap test, selectivity
│   ├── matched_survival.py    # matched design, McNemar, permutation test, logistic regression, Holm
│   └── data_utils.py          # 27-language panel (PANEL_LANGS), FLORES, WikiText streams, windows
├── scripts/
│   ├── run_phase0_formal_replication.py   # RQ0: Duan replication, axes, pruning, layers, gate, Llama
│   ├── run_feature_restoration_patching.py# RQ3: causal restoration
│   ├── run_phase1_selectivity_pipeline.py # selectivity tagging (FLORES dev)
│   ├── run_phase1_survival_quintile_matching.py  # RQ1/RQ2 matched survival (FLORES devtest)
│   ├── statistical_analysis.py            # confirmatory tests (H1–H3, Holm)
│   ├── generate_master_results.py         # -> reports/final_submission_results.json + paper/tables/*.tex
│   ├── slurm/                             # run_all.sbatch, phase0_final.sbatch, phase1_rerun.sbatch
│   └── (mid-submission scripts: W0/multilang sanity checks, demo, figures)
├── tests/                     # 51 CPU tests incl. tiny-model end-to-end runs (no downloads)
├── reports/                   # all run JSONs, final_submission_results.json, final_audit.md, progress_log.md
├── paper/                     # main.tex, references.bib, tables/ (auto-generated), figures/, ACL style
├── presentation/              # final viva deck (+ mid_viva/ archive)
└── figures/                   # mid-submission figures
```

## Reproduction

```bash
git clone https://github.com/TH4KUR/always-late.git && cd always-late
pip install -r requirements.txt          # torch 2.13, transformers 5.17 (>= 4.50 required for logits_to_keep)
python -m pytest tests/ -q               # 51 tests, CPU only, no model downloads
```

**Full pipeline on the Ada cluster** (one GPU, ≥ 11 GB; ~6 GPU-hours on an RTX 2080 Ti: phase-0 Gemma 1.7 h, restoration 2 × 1.6 h, phase-1 0.75 h, Llama 0.5 h):

```bash
sbatch scripts/slurm/run_all.sbatch      # tests -> phase-0 Gemma -> restoration -> phase-1 -> Llama -> aggregator
sbatch scripts/slurm/phase1_rerun.sbatch # phase-1 only (selectivity + matched survival + aggregator)
```

Before rerunning Phase 1, delete any stale `reports/selectivity_results_27lang_v2.json` built before commit `ede9a3d`. The survival script refuses it otherwise.

**Individual steps:**

```bash
python scripts/run_phase0_formal_replication.py --model gemma-2-2b --target_tokens 50000 \
    --context_modes chunked --layers 3,12,20 --topk_gate_k 82 \
    --granularities per_output_channel,per_input_channel,per_tensor --wanda 0.4,0.5 --magnitude 0.1625 \
    --budget_checkpoints 2048,10000,25000
python scripts/run_feature_restoration_patching.py --tag gemma-2-2b_int6
python scripts/run_feature_restoration_patching.py --tag gemma-2-2b_int6_upto12 --quant_scope upto_layer
python scripts/run_phase1_selectivity_pipeline.py --tokens 1500 --output reports/selectivity_results_27lang_v2.json
python scripts/run_phase1_survival_quintile_matching.py --report reports/selectivity_results_27lang_v2.json \
    --bitwidths 8,7,6,5,4 --tokens 10000 --matching nn --match_on rate,peak \
    --confirmatory_bitwidths 7,6 --h3_bitwidth 6 --output reports/phase1_survival_results_27lang_matched.json
python scripts/run_phase0_formal_replication.py --model llama-3.2-1b --target_tokens 50000 --chunk_len 512
python scripts/generate_master_results.py   # regenerates every paper table from the JSONs
```

**Paper:** upload `paper/` to Overleaf (pdfLaTeX), or compile locally with `cd paper && latexmk -pdf main.tex`. The paper needs `booktabs` and `adjustbox`.

## Models, SAEs and data

| Resource | Link |
|---|---|
| Gemma-2-2B (bf16 mirror) | [`unsloth/gemma-2-2b`](https://huggingface.co/unsloth/gemma-2-2b) |
| Gemma Scope residual SAEs (16k; L3 `average_l0_59`, L12 `average_l0_82`, L20 `average_l0_71`) | [`google/gemma-scope-2b-pt-res`](https://huggingface.co/google/gemma-scope-2b-pt-res) |
| Llama-3.2-1B (ungated mirror) | [`unsloth/Llama-3.2-1B`](https://huggingface.co/unsloth/Llama-3.2-1B) |
| FaithfulSAE TopK SAE (`blocks.12.hook_resid_pre`, 14,336 latents, k = 48) | [`seonglae/Llama-3.2-1B-sae`](https://huggingface.co/seonglae/Llama-3.2-1B-sae) |
| FLORES-200 | [Meta NLLB release](https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz) |
| WikiText-2-raw | [`Salesforce/wikitext`](https://huggingface.co/datasets/Salesforce/wikitext) |
| Reference audit | Duan (2026), [arXiv:2606.03002](https://arxiv.org/abs/2606.03002) |

No models were trained or uploaded (no HuggingFace or WandB project links): every SAE is a frozen public release.

## History

The mid-submission (October 2026) reported ~98% survival on 2,048 tokens and null RQ1/RQ2 results from a design that compared only five features per language on mismatched token sets. [`reports/final_audit.md`](reports/final_audit.md) documents why those numbers diverged from Duan (2026) and how the final design fixes them. The mid-submission deck is archived in `presentation/mid_viva/`.
