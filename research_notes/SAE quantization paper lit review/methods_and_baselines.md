# Methodological standards and cheap experiments for SAE features under quantization (Gemma-2-2B)

Note on the closest prior work. arXiv:2606.03002 (Duan, "Perplexity Can Miss SAE Feature Damage Under Quantization") uses the same SAE (Gemma Scope canonical residual SAE, layer 12, 16k), the same per-channel RTN fake quantization at INT8 to INT4, and the same R>0.9 survival threshold. The repo already references it (`reports/duan_codebase_audit.md`, `paper/course-report/references.bib`). Reviewers will judge novelty against it, so the experiments ranked below are the ones it does *not* do: realistic quantizers, causal and behavioral tests, more layers, and noise-floor baselines. Its stated limitations are "simulated RTN quantization", one read-out layer per model, and "not downstream tasks or causal interventions such as steering" — [arXiv 2606.03002](https://arxiv.org/html/2606.03002v2)

## Q1. Realistic quantization methods for Gemma-2-2B in HF, SAE compatibility, Gemma-2 gotchas

### Takeaway
The cheapest realistic additions are (a) **GGUF k-quants loaded through transformers' GGUF dequantizing loader**, which supports gemma2, (b) **HQQ** (no calibration, 1/2/3/4/8 bit, quantized at load time), and (c) **bitsandbytes NF4 / LLM.int8**. All three give an ordinary HF Gemma2 module tree, so the same residual-stream hook and Gemma Scope SAE work unchanged. AWQ is costlier: AutoAWQ is archived, but a community W4G128 Gemma-2-2B AWQ checkpoint exists.

### Cited Findings
- Transformers integrates 20+ quantization methods through `from_pretrained`. Most quantize at load time with no calibration data; GPTQ is the exception. AWQ, AutoRound, AQLM, compressed-tensors and GGUF can only be loaded from a pre-quantized checkpoint — [HF quantization overview](https://huggingface.co/docs/transformers/main/en/quantization/overview)
- bitsandbytes 4-bit is a one-line `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)` — [HF quantization overview](https://huggingface.co/docs/transformers/main/en/quantization/overview)
- HQQ needs no calibration data and supports 1, 2, 3, 4 and 8 bits (`HqqConfig(nbits=4, group_size=64)`), CUDA only. It cannot offload to CPU, and `skip_modules` defaults to `["lm_head"]`. `dynamic_config` sets bits per projection type, such as attention vs MLP, but not per layer — [HF HQQ docs](https://huggingface.co/docs/transformers/main/en/quantization/hqq)
- GGUF in transformers: architectures other than Qwen3.5 go through a legacy loader that "always dequantizes" to a dense model in the requested dtype. `GgufConfig(dequantize=True)` forces this — [HF GGUF docs](https://huggingface.co/docs/transformers/main/en/gguf). The loader's architecture map includes `gemma2`, with a dedicated `Gemma2TensorProcessor` that handles norm-weight conventions — [transformers ggml.py](https://github.com/huggingface/transformers/blob/main/src/transformers/integrations/ggml.py), [modeling_gguf_pytorch_utils.py](https://github.com/huggingface/transformers/blob/main/src/transformers/modeling_gguf_pytorch_utils.py) (grep of current main, checked 2026-12-05)
- Pre-quantized GGUF checkpoints for Gemma-2-2B exist on the Hub, for example an imatrix GGUF set for gemma-2-2b-it. The HF hub space `ggml-org/gguf-my-repo` builds GGUFs for any repo — [duyntnet GGUF](https://huggingface.co/duyntnet/gemma-2-2b-it-imatrix-GGUF), [HF overview, "Other tools"](https://huggingface.co/docs/transformers/main/en/quantization/overview)
- AWQ: AutoAWQ is deprecated and its repo is archived. The last tested setup was Torch 2.6.0 / Transformers 4.51.3, and vLLM's llm-compressor is now the recommended AWQ path — [vLLM AutoAWQ docs](https://docs.vllm.ai/en/latest/features/quantization/auto_awq.html). A community `radi-cho/gemma-2-2b-AWQ` (W4G128) reports WikiText-2 PPL 11.05 and C4 PPL 12.99, but it needed an AutoAWQ PR for Gemma2 support — [radi-cho/gemma-2-2b-AWQ](https://huggingface.co/radi-cho/gemma-2-2b-AWQ)
- Community 4-bit GPTQ checkpoints exist for the base model (`shuyuej/gemma-2-2b-GPTQ`) — [HF](https://huggingface.co/shuyuej/gemma-2-2b-GPTQ). I did not verify them.
- Gemma-2 gotchas: attention logit softcapping (default 50.0) and final-logit softcapping (default 30.0) — [HF Gemma2 docs](https://huggingface.co/docs/transformers/model_doc/gemma2). A Gemma team member said softcapping is incompatible with FlashAttention, and HF changed Gemma-2 defaults to `eager` attention because "most of the issues with Gemma 2 come from having the FA2/SDPA on by default" — [gemma-2-9b-it discussion](https://huggingface.co/google/gemma-2-9b-it/discussions/9), [gemma-2-27b discussion](https://huggingface.co/google/gemma-2-27b/discussions/12)
- BOS: Gemma Scope SAEs were trained only on tokens "which are neither BOS, EOS, nor padding", and special tokens are masked during evaluation — [Gemma Scope tech report](https://arxiv.org/html/2408.05147v2). Kissane et al. found that SAE transfer failures came from outlier-norm activations such as BOS, which cause cascading errors, and filtered them out — [LessWrong](https://www.lesswrong.com/posts/fmwk6qxrpW8d4jvbd/saes-usually-transfer-between-base-and-chat-models)
- Gemma Scope SAEs are rescaled after training so inference needs no input normalization. Training used activations scaled to unit mean squared norm — [Gemma Scope tech report](https://arxiv.org/html/2408.05147v2)

### Inferences
- **Top pick: GGUF Q8_0 / Q6_K / Q5_K_M / Q4_K_M (and Q4_0 as a legacy-RTN analogue).** Make the GGUFs from `google/gemma-2-2b` with llama.cpp `convert_hf_to_gguf.py` + `llama-quantize` (CPU only, minutes for 2B), then load each with `gguf_file=..., dtype=bfloat16/float32`. This is still "fake quant" (dequantized weights in float), but the *weight values* match what llama.cpp deploys, which answers the "no real deployment formats" criticism. Caveat: GGUF also quantizes `token_embd`, while the current pipeline keeps embeddings in full precision. Report this, or keep the embedding in full precision for a like-for-like comparison. Check that the dequantized model at F16/BF16 GGUF reproduces the HF FP logits; this is a necessary sanity null.
- **HQQ 8/4/3-bit (group 64)** costs about one config line and adds a calibration-free, group-wise, optimized-zero-point method. Hooking works if the hook is on the decoder-layer output (residual stream), not inside the Linear modules.
- **bitsandbytes NF4 and LLM.int8** are the most common "consumer deployment" formats. LLM.int8 keeps outlier features in fp16 (mixed precision), so it is a good contrast to per-channel INT8. Both fit in 6 GB for a 2B model. Hooks on residual-stream outputs are unaffected.
- **Skip AWQ** unless time remains. The toolchain is archived and Gemma2 support needed a PR. If needed, load the `radi-cho` checkpoint or use llm-compressor on the rented GPU.
- Use eager attention everywhere, including inside the quantized variants, so FP vs quant differences are not confounded by attention kernel. Exclude BOS positions from all survival and correlation statistics, as Gemma Scope does. BOS outlier norms will dominate Pearson correlations otherwise.

### Gaps
- No source found that confirms or refutes fp16 overflow/NaN in Gemma-2-2B. bf16/fp32 is the safe default but unverified here.
- I did not verify that bitsandbytes and HQQ quantized Gemma-2-2B checkpoints run without errors; this is inferred from general docs. A smoke test is needed.
- I found no paper that applies Gemma Scope SAEs to GGUF/HQQ/bnb models specifically.

## Q2. Gemma Scope / Gemma Scope 2 / Llama Scope availability; cost of a 3-layer sweep

### Takeaway
Gemma Scope for Gemma-2-2B has 16k and 65k residual SAEs on **all 26 layers**, and 1M on layers 5/12/19. A 3-layer sweep (e.g., layers 6, 12, 18 at 16k canonical) is cheap: one model load per quant config, three hooks in one forward pass. Gemma Scope 2 (Dec 2025) covers all Gemma 3 sizes (270M to 27B, PT and IT) with Matryoshka JumpReLU SAEs, a viable second-model replication on Gemma-3-1B/4B. Llama Scope (Llama-3.1-8B) is too large for 6 GB.

### Cited Findings
- Gemma-2-2B residual SAEs come in these widths: 16.4K on all 26 layers (4B tokens); 65K on all 26 layers (8B tokens); 131K/262K/524K on layer 12 only; 1M on layers 5, 12, 19 — [Gemma Scope tech report](https://arxiv.org/html/2408.05147v2)
- HF repo layout is `layer_N/width_16k/average_l0_X`. Canonical SAEs (L0 closest to 100) load via SAELens release `gemma-scope-2b-pt-res-canonical`, `sae_id="layer_{N}/width_16k/canonical"` — [HF gemma-scope-2b-pt-res](https://huggingface.co/google/gemma-scope-2b-pt-res)
- Gemma Scope 2 was announced December 19, 2025, for all Gemma 3 sizes 270M to 27B — [DeepMind blog](https://deepmind.google/blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior/)
- Gemma Scope 2 details: all 10 Gemma 3 models (PT and IT); residual, MLP-out and attention-out SAEs on every layer; 16k and 262k widths at two L0 levels; extra sweeps at 25/50/65/85% depth up to 1M width. All are JumpReLU with Matryoshka loss and a frequency penalty. The 262k medium-L0 version is recommended for most users. Collection: `google/gemma-scope-2` — [LessWrong announcement](https://www.lesswrong.com/posts/YQro5LyYjDzZrBCdb/announcing-gemma-scope-2)
- Llama Scope: 256 SAEs on Llama-3.1-8B-Base, every layer and sublayer, 32K and 128K widths, TopK post-processed to JumpReLU — [arXiv 2410.20526](https://arxiv.org/html/2410.20526v1), [HF model card](https://huggingface.co/OpenMOSS-Team/Llama-Scope/blob/main/README.md)
- Duan reports survival only at layer 12 for Gemma, with a single layer-2 check on Pythia — [arXiv 2606.03002](https://arxiv.org/html/2606.03002v2)

### Inferences
- **3-layer sweep cost:** activations for 16k SAEs are cheap (16k x tokens). The dominant cost is forward passes, which are shared across layers. Hook `blocks.{6,12,18}` (or 5/12/19, to reuse the 1M SAEs) in the same pass. Expect around 1.1 to 1.3x the current layer-12 runtime per quant config. Prediction to test: survival declines with depth, because quantization error accumulates. Showing that pattern would directly address "single layer".
- **Width sweep at layer 12 (16k vs 65k vs 262k)** is also cheap, uses the same activations, and tests whether finer features are more fragile.
- **Second model:** Gemma-3-1B-PT with Gemma Scope 2 16k residual SAE at a middle layer fits easily on 6 GB. It replicates on a newer SAE recipe (Matryoshka), which reviewers may value more than another Gemma-2 layer. Check SAELens release names before committing.
- Llama Scope would need the rented GPU (8B in bf16 is about 16 GB). It is probably not worth it in 8 days.

### Gaps
- Exact Gemma Scope 2 HF repo IDs and SAELens release names were not verified.
- Whether layers 6 and 18 have canonical 16k SAEs listed in SAELens was not checked individually; the tech report says all 26 layers exist.

## Q3. SAE evaluation standards; feature matching and thresholds; is "own-feature nearest-neighbour among 16k" meaningful?

### Takeaway
Standard cross-model feature matching uses activation correlation or Hungarian matching on encoder/decoder cosine, with about 0.7 as a common "shared" threshold. Across SAE seeds, only about 30 to 42% of latents are shared, which gives a useful noise floor. A 1-of-16k nearest-neighbour identity test on fingerprints is weak, because with a fixed SAE dictionary even generic, non-feature-specific drift preserves NN identity when features are nearly orthogonal. Stronger alternatives: margin or rank statistics, a decoder-direction-only baseline, a random-direction control, and matched-magnitude noise.

### Cited Findings
- SAEBench (ICML 2025) has eight metrics: absorption, autointerp, L0/loss recovered, RAVEL, spurious correlation removal, targeted probe perturbation, sparse probing, unlearning. Its key finding is that proxy-metric gains do not reliably transfer to practical performance — [arXiv 2503.09532](https://arxiv.org/abs/2503.09532), [Neuronpedia SAEBench](https://www.neuronpedia.org/sae-bench/info), [PyPI sae-bench](https://pypi.org/project/sae-bench/)
- Paulo & Belrose match latents between SAEs with the Hungarian algorithm on encoder and decoder cosine. A latent counts as "shared" only if both matchings agree and cosine ≥ 0.7, a threshold chosen where the shared fraction stabilizes. 42% are shared for Pythia-160M (32K), 30% for Llama-3-8B (131K). Max-cosine matching gives nearly the same fraction. Mean matched similarity is 0.72 for same-index pairs vs 0.33 otherwise — [arXiv 2501.16615](https://arxiv.org/html/2501.16615)
- Lan et al. pair SAE features across different LLMs by activation correlation, then compare spaces with SVCCA/RSA. Similarity is highest in middle layers — [arXiv 2410.06981](https://arxiv.org/abs/2410.06981v4)
- Kissane et al.: base-model SAEs splice into chat models with similar CE loss (Mistral-7B, Qwen-1.5-0.5B), but not for Gemma v1 2B, because of large weight differences and outlier-norm (BOS) activations — [LessWrong](https://www.lesswrong.com/posts/fmwk6qxrpW8d4jvbd/saes-usually-transfer-between-base-and-chat-models)
- Gemma Scope reports PT SAEs transfer to IT models measured by delta loss, and FVU is less favourable — [Gemma Scope tech report](https://arxiv.org/html/2408.05147v2)
- Duan's controls: FP16-vs-FP16 null (mean r = 1.0); random token-subset variability under 1 pp; threshold sensitivity sweep (Appendix B); 5-fold CV AUC reported as mean ± sd — [arXiv 2606.03002](https://arxiv.org/html/2606.03002v2)

### Inferences (proposed stronger identity tests, all cheap since the fingerprints already exist)
- **Report a margin, not just top-1:** for each feature, cos(own) minus max cos(other), and the rank of the own feature. Plot the distribution at INT8 to INT4. A high top-1 rate with collapsing margins is a different story from a stable margin.
- **Decoder-only baseline:** the logit-change fingerprint of feature *j* is largely W_U·(d_j pushed through later layers). Compute a "static" fingerprint W_U·d_j (direct logit attribution, no forward pass) and show how much identity is retrievable from that alone. If 99% is retrievable from the decoder direction alone, then "99.7% identity" mostly reflects near-orthogonality of the 16k decoder directions, not feature preservation.
- **Generic-perturbation control:** add isotropic Gaussian noise to weights, or to the residual stream, with an L2 error matched to INT4, and recompute identity and fingerprint cosine. If matched noise gives the same numbers, the effect is generic drift, not quantization-specific. This directly tests the "generic vs feature-specific" weakness. Magnitude pruning at matched PPL is another control already used by Duan.
- **Random-direction / shuffled-feature null:** fingerprints for random unit directions with norms matched to decoder vectors give chance-level identity and cosine distributions.
- **Hungarian / 0.7 threshold reporting:** present "fraction of features with fingerprint cosine ≥ 0.7 *and* own-feature top-1", mirroring Paulo & Belrose, and contrast it with their 30 to 42% seed-to-seed floor. Quantized features are far more stable than features across SAE seeds, which is a useful calibration sentence.
- **Harder retrieval set:** restrict the candidate pool to the k nearest neighbours of each feature in FP decoder space (e.g., k = 10 or 50) and test identity there, instead of among 16k mostly-unrelated features.

### Gaps
- I found no published paper that uses an "identity retrieval among SAE features" test under quantization, so no established threshold exists. The proposals above are my reasoning, not literature standards.
- SAEBench metrics need specific pipelines. Running sparse probing or absorption on a quantized model is possible (SAE frozen, model swapped), but I did not check the effort.

## Q4. Behavioural tests for language features

### Takeaway
The literature standard for language-feature causality is FastText language-ID success rate after steering or ablation, plus semantic preservation (LaBSE) or translation quality (COMET/chrF on FLORES). Gemma Scope 16k residual SAEs on Gemma-2-2B are already used this way. A "does steering/ablation still work at INT4?" test is cheap and is the behavioural evidence reviewers will want.

### Cited Findings
- Chou et al. (Causal Language Control via Sparse Feature Steering) use Gemma Scope 16k residual SAEs on Gemma-2-2B and 9B. They steer a single feature at one layer and score each output 1/0 by FastText target-language ID, reporting up to 90% success. Semantic preservation is LaBSE cosine to the English prompt (0 if the language check fails). Setup: 500 Dolly-15k prompts, 1,000 Tatoeba pairs per language for feature ID, temperature 0.5, max 50 to 64 tokens, top-3 features per layer. Steering is most effective in mid-to-late layers — [arXiv 2507.13410](https://arxiv.org/html/2507.13410v2)
- Deng et al. (ACL 2025) define a monolinguality metric for SAE features and find that directional ablation of language-specific features mainly hurts the target language's capability — [arXiv 2505.05111](https://arxiv.org/pdf/2505.05111), [ACL](https://preview.aclanthology.org/anlp-naacl/2025.acl-long.229.pdf)
- A 2026 paper argues SAE-based language steering is brittle and hard to reproduce, with success varying across models and layers (Gemma-2-9B, JumpReLU) — [arXiv 2605.23036](https://arxiv.org/html/2605.23036)
- A paper on Gemma 2/3 translation features reports that ablating one feature degrades COMET in every Gemma 2 setting — [arXiv 2609.04808](https://arxiv.org/pdf/2609.04808)

### Inferences
- **Cheapest behavioural test (about 1 day):** pick the 5 to 10 language features already identified. On 100 to 200 English prompts, steer each feature (add α·d_j at layer 12, sweeping α over e.g. 4 values) in FP vs INT8/INT6/INT4 and the realistic formats. Measure FastText success rate and LaBSE (or chrF to a reference translation). The key claim to test: "steering success at INT4 is within X pp of FP" (or not), with bootstrap CIs over prompts. Greedy decoding with 32 to 48 new tokens keeps it fast on 6 GB.
- **Ablation version:** zero the feature on FLORES-200 devtest sentences in the target language (about 1,000 sentences) and measure the NLL increase on target vs non-target languages. A selectivity ratio, compared across precisions, extends the current NLL-vs-control-feature design.
- The Belebele null is consistent with Q&A accuracy being insensitive at these bit widths; NLL/fluency and language-ID measures are more sensitive. Frame Belebele as a "task metric misses it" result, which agrees with Duan's thesis.

### Gaps
- I did not extract Deng et al.'s exact metric formula or datasets (PDF not parseable via fetch).
- No source applies language-feature steering to quantized models specifically. This is an open niche.

## Q5. Statistical reporting norms for small interpretability workshop papers

### Takeaway
Comparable papers report means with sd or CIs across seeds or subsets, null baselines (identical-model comparison), threshold-sensitivity sweeps, and matched controls. A minimal credible package: bootstrap 95% CIs over tokens/prompts/features, paired tests vs matched controls, multiple-comparison correction across bit widths and methods, and a threshold sweep for R>0.9.

### Cited Findings
- Duan reports an FP16-vs-FP16 null, survival stability across token budgets (60.7 to 62.8% over 50k to 200k tokens), variation across 3 random 100k-token subsets (under 1 pp), threshold sensitivity, seed-reproducibility of the INT7 PPL drop, and CV AUC as mean ± sd — [arXiv 2606.03002](https://arxiv.org/html/2606.03002v2)
- Paulo & Belrose choose the 0.7 threshold where the shared fraction plateaus and report sensitivity in an appendix figure — [arXiv 2501.16615](https://arxiv.org/html/2501.16615)
- SAEBench warns that proxy metrics do not reliably predict practical performance, so behavioural/downstream checks are expected alongside proxies — [arXiv 2503.09532](https://arxiv.org/abs/2503.09532)

### Inferences (prioritized checklist for the 8-day window)
1. Bootstrap 95% CIs (resample sequences, not tokens, because tokens are autocorrelated) on survival %, ablation ΔNLL, and fingerprint cosine. Cost: minutes.
2. Paired test (Wilcoxon signed-rank or permutation) for each feature's ablation effect vs its matched control. Report effect sizes and Holm/BH correction across bit widths × methods.
3. Threshold sweep for survival (R from 0.5 to 0.99) as a curve, not only 0.9.
4. Nulls: FP vs FP (different batch/seed); FP vs FP with eager vs SDPA attention (kernel noise floor); a matched-norm Gaussian weight-noise control (the generic-drift test).
5. Report the number of active features, tokens, sequences, and exact quant configs (group size, symmetric/asymmetric, which modules, embeddings quantized or not).

### Gaps
- I found no venue-specific statistical guideline for interpretability workshops. The norms above come from comparable papers plus standard practice, not a cited rule.

## Prioritized cheap-experiment list (synthesis; effort for 6 GB GPU unless noted)
1. **Identity-test hardening** (margins/ranks, decoder-only DLA baseline, random-direction null, k-NN-restricted retrieval). Uses existing fingerprints; about 0.5 day. Addresses the "99.7% identity is weak" criticism.
2. **Matched-noise generic-drift control** (Gaussian weight noise at INT4/INT6-matched L2 or PPL). About 0.5 to 1 day. Addresses "generic drift vs feature-specific".
3. **Realistic formats: GGUF (Q8_0, Q6_K, Q4_K_M, Q4_0) via transformers dequant, plus HQQ 4/8, plus bnb NF4/LLM.int8.** About 1 to 1.5 days. Addresses "no deployment formats" and is the main differentiation from Duan.
4. **3-layer sweep (5/12/19 or 6/12/18, 16k canonical)** in the same forward passes. About 0.5 to 1 day.
5. **Language-feature steering/ablation behavioural test** (FastText success + LaBSE/chrF on FLORES), FP vs INT4 vs one realistic format. About 1 to 1.5 days.
6. **Statistics pass** (bootstrap CIs, paired tests, threshold curve, nulls). About 0.5 day.
7. Optional: replicate one headline number on Gemma-3-1B with Gemma Scope 2 (about 1 day), or a 65k/262k width check at layer 12 (about 0.5 day).
