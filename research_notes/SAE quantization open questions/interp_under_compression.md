# Open questions in 2025-2026 literature on interpretability under model compression

Date of search: Dec 2026. Method note: quotes below are as returned by a fetch tool that summarises pages and sometimes truncates quotes; strings in "double quotes" were returned as direct quotes, everything else is paraphrase. Limitations/future-work sections were read via arXiv HTML for 2603.25325, 2603.25035, 2609.06473, 2506.12044, 2508.16785, 2507.15977, 2606.03002. NOT verified against full PDFs. ~20 tool calls, so coverage is not exhaustive.

## Q1. Which concrete questions do authors say they cannot answer yet or leave to future work?

### Takeaway
Authors repeatedly leave open: (a) causal/behavioural validation of feature-level damage, (b) quantization (as opposed to pruning) for SAE transfer, (c) extreme low bit (2-3 bit) and real kernels (GPTQ/AWQ, not simulated RTN), (d) larger scale, (e) downstream/generative tasks, (f) why feature-level and causal importance diverge, (g) non-English evaluation.

### Cited Findings
- Duan, "Perplexity Can Miss SAE Feature Damage Under Quantization" (v1 title "How Quantization Changes Interpretable Features: A Sparse Autoencoder Analysis of Language Models"), Pythia-70M + Gemma-2-2B, frozen public residual SAE, simulated round-to-nearest INT8-INT4. Future work: "view causal validation as the next step" (tool-returned quote), i.e. whether feature changes alter steering, auditing or safety behaviour (paraphrase). Limitation: "Our study is limited to two model families"; measures correlation and perplexity, not downstream tasks or causal interventions. Result: on Gemma-2-2B INT7 improves perplexity while degrading 18.7% of active features; survival predictable from FP feature statistics (AUC 0.92-0.97); quantization and pruning hit overlapping features. — [arXiv 2606.03002](https://arxiv.org/html/2606.03002)
- Gupte, Chhabra, Khalili, "On the transferability of SAEs for interpreting compressed models" (GPT-2 Small, Gemma-2-2B, WANDA pruning only). "Future work may explore the generalization of these findings to quantized and low-rank compressed models." Conclusion: retraining SAEs per compressed variant "may be unnecessary". No limitations section. Quantization is untested. — [arXiv 2507.15977](https://arxiv.org/html/2507.15977)
- Borobia, Seguí-Mas, Tormo-Carbó, "How Pruning Reshapes Features" (Gemma 3 1B, Gemma 2 2B, Llama 3.2 1B; magnitude/Wanda 0-60%). Limitations: "All models in this study are in the 1-2B parameter range."; "It remains unclear whether the patterns we observe-particularly the rare-feature survival advantage-hold at larger scales"; "We study one-shot pruning without fine-tuning."; "Pruning followed by retraining ... may yield different feature dynamics"; low mutual-nearest-neighbour rates (2-4%) make cross-condition comparison hard. Discussion: "Understanding this divergence is an important direction for future work" (divergence = geometric survival does not predict causal importance). — [arXiv 2603.25325](https://arxiv.org/html/2603.25325)
- Elluru et al., "Mechanistically Interpreting Compression in VLMs" (pruning + quantization, circuits + crosscoders). Limitations: "Experiments on model families are restricted to small-mid sizes models"; "the AI safety implications were evaluated on VLMs where only the decoder is safety trained"; benchmark has limited samples per category (38 categories). Conclusion motivates "mechanism-aware, task-specific compression". Finding: pruning keeps circuits but rotates/attenuates features; quantization changes circuits more but surviving features stay better aligned. — [arXiv 2603.25035](https://arxiv.org/html/2603.25035)
- Bhandari & Wade, "Steering Under Compression" (4 models 7-9B, bitsandbytes INT8/NF4, CAA). Limitations: "We study only bitsandbytes weight-only quantization (INT8, NF4)"; "We use a single steering method (CAA) at a single site and layer per model."; "All evaluation is in English."; reports k=3/4 descriptive, not preregistered K=12 confirmatory pool. Deferred: "Cross-application of the FP16-extracted vector to quantized models" "is deferred to follow-up work." Finding: steering vector cosine to FP16 0.989-0.998 (INT8), 0.945-0.990 (NF4). — [arXiv 2609.06473](https://arxiv.org/html/2609.06473)
- Chang, Zhang, Thomason, Jia, "Why Do Some Inputs Break Low-Bit LLM Quantization?" (3-4 bit, 7B-70B). Limitations: "We conduct our main experiments on FineWeb and use NLL as our evaluation metric, which does not consider downstream tasks."; "We invite future work beyond intrinsic analysis to extrinsic, downstream tasks."; "We do not cover sub-3-bit settings". Mechanism claim: residual-stream magnitudes of FP model predict quantization error; high-error inputs depend on precise late-layer residuals; MLP gate outputs matter. — [arXiv 2506.12044](https://arxiv.org/html/2506.12044)
- Singh & Sajjad, "Interpreting the Effects of Quantization on LLMs" (4/8-bit; calibration, dead neurons, salient neurons, redundancy). "our experiments were limited to specific quantization configurations, model sizes, and datasets"; "Extreme quantizations such as 2-bit and 3-bit can be added to explore the effects within these quantizations."; "generative tasks such as coding, summarization etc. can be explored." — [arXiv 2508.16785](https://arxiv.org/html/2508.16785)
- Kissane et al. 2024 (Mistral-7B, Qwen 1.5 0.5B; base->chat SAE transfer; blog post, not arXiv; outside 2025-26 window but foundational). Open: "If the residual streams are so similar, then what causes chat models to e.g. refuse while base models do not?"; feature-level analysis wanted: "how many features are the same, how many are modified, how many are new / deleted"; limits: "we filtered out activations with outlier norms."; "It's possible that the results vary across different layers and sites."; "If fine-tuned SAEs are less interpretable (despite the similar L0), then they will be less useful." Gemma v1 2B was the clear transfer failure. — [LessWrong](https://www.lesswrong.com/posts/fmwk6qxrpW8d4jvbd/saes-usually-transfer-between-base-and-chat-models)
- Paulo & Belrose, "SAEs Trained on the Same Data Learn Different Features" (ICLR 2026): only ~30% of features shared across seeds in a 131K-latent Llama-3 8B SAE; SAE features are "a pragmatically useful decomposition". I did NOT read its limitations section (unverified). Relevance: a seed-variance baseline is needed before attributing feature change to quantization. — [arXiv 2501.16615](https://arxiv.org/abs/2501.16615v2)
- quant-lens (GitHub repo, not a paper; unreviewed): GPT-2 small, RTN/AWQ-style/W8A8, same pretrained SAEs. Roadmap: "Run the full suite on Gemma 2 2B with Gemma Scope"; validate vs real kernels (GPTQ/bitsandbytes); explain why group-wise AWQ has better output KL but worse feature correlation at 3 bits (unexplained); caveat that pretrained SAEs may not fit quantized activations (variance explained drops, can go negative). — [GitHub](https://github.com/iamartyaa/quant-lens)

### Inferences
- The single most-stated gap is "does feature-level damage matter causally/behaviourally?" (Duan, Borobia, Bhandari, Chang all point at it).
- SAE-fit confound: when a frozen SAE is applied to quantized activations, lower reconstruction may reflect SAE mismatch rather than lost features (quant-lens flags it; Gupte measures reconstruction directly). A clean design reports both reconstruction/variance-explained and feature correlation.

### Gaps
- Full limitations text of Duan beyond the fetched summary not checked; Paulo & Belrose limitations not read; Elluru/Borobia future-work wording is brief because papers have no future-work sections.

## Q2. Which questions appear in MULTIPLE papers?

### Takeaway
Four recur: causal/downstream validation; scale beyond ~2B/7B; extreme (2-3 bit) and real-kernel quantization; geometric feature survival vs causal importance.

### Cited Findings
- Causal/behavioural validation: Duan (2606.03002, "causal validation as the next step"), Borobia (2603.25325, geometric survival "does not predict causal importance"), Bhandari (2609.06473, steering transfer deferred), Chang (2506.12044, "extrinsic, downstream tasks"), Singh & Sajjad (2508.16785, generative tasks).
- Quantization extension of SAE transfer: Gupte (2507.15977, quantized and low-rank), Duan (extends pruning audit of Borobia to quantization), quant-lens roadmap (Gemma Scope + GPTQ).
- Scale/model coverage: Borobia, Elluru, Bhandari, Duan ("two model families"), Singh & Sajjad.
- Low-bit / real kernels: Chang (<3 bit excluded), Singh & Sajjad (2-3 bit), Bhandari (only bitsandbytes), Duan (simulated RTN), quant-lens (simulated).
- Non-English: Bhandari ("All evaluation is in English."). Multilingual quantization papers exist but are behavioural (see Q4).
- Sources as cited above.

### Inferences
- Causal validation of SAE-feature survival under real quantizers is the strongest consensus gap. Combining it with a non-English axis is not asked for explicitly except by Bhandari's English-only caveat.

### Gaps
- No count of citations or community surveys; "multiple papers" is based only on those I read.

## Q3. Which are answerable with Gemma-2-2B + Gemma Scope (L12, 16k) + GPTQ 4/6-bit + FLORES-200 (27 langs) on one 11 GB GPU in a few weeks?

### Takeaway
Feasible: GPTQ-vs-RTN feature survival on Gemma-2-2B, per-language feature survival on FLORES-200, causal check by steering/ablation of SAE features (language-feature steering) and downstream metrics (loss, language-ID, translation-like probes), seed/SAE-fit controls. Not feasible: scale >2B, sub-3-bit sweeps at breadth, multiple model families (maybe one extra small model).

### Cited Findings
- Gemma-2-2B (2.6B params) at fp16 is about 5.2 GB; GPTQ quantization of a 2B model is routinely done on small GPUs (my general knowledge, unverified here). Gemma Scope SAEs are the standard dictionary set used by Duan and Gupte for Gemma-2-2B — [arXiv 2606.03002](https://arxiv.org/html/2606.03002), [arXiv 2507.15977](https://arxiv.org/html/2507.15977).
- Language-specific SAE features and steering on Gemma-family models are established tools: SAE-LAPE [arXiv 2507.11230](https://arxiv.org/abs/2507.11230); Deng et al. [arXiv 2505.05111](https://arxiv.org/pdf/2505.05111); causal language control by editing SAE features [arXiv 2507.13410](https://arxiv.org/pdf/2507.13410); multilingual SAE layer selection on Gemma-2-9B [arXiv 2605.23036](https://arxiv.org/html/2605.23036).
- Feasibility by question (mine): 
  - Real GPTQ vs simulated RTN on same SAE: yes. Uses Gupte/Duan's metrics (per-feature Pearson, reconstruction).
  - Causal validation via steering/ablation under 4/6-bit: yes, one site (L12) mirrors Bhandari's single-site limitation.
  - Per-language survival: yes (FLORES-200 parallel text gives matched content across 27 languages); novel axis.
  - Does survival depend on feature frequency/strength (Borobia says rare survive better under pruning; Duan says strong features survive better under quantization, quant-lens agrees)? yes; a direct contradiction-to-test across compression types.
  - Seed variance baseline (Paulo & Belrose): needs multiple SAEs; only one Gemma Scope 16k at L12 exists with width/L0 variants, so seed-variance control is NOT directly possible; could use different L0 variants of same width or train a small SAE (heavy for 11 GB).
  - 70B, 3-bit-below, downstream generative: no.

### Inferences
- The setup differs from Duan on: real GPTQ not simulated RTN, 4/6-bit, 27 languages, causal test. Main risk is overlap on Gemma-2-2B feature survival, which Duan already reports for RTN.

### Gaps
- GPU memory/time estimates are not sourced; test quickly before committing. Which Gemma Scope L12 16k variant(s) and L0 variants are available was not checked.

## Q4. Has anyone already answered each (2026 search)?

### Takeaway
Partly. Feature survival on Gemma-2-2B under simulated RTN: answered (Duan). SAE transfer to pruned models: answered (Gupte, Borobia). Steering vector survival: answered for bitsandbytes INT8/NF4 at 7-9B in English (Bhandari). Not found: SAE features + real GPTQ/AWQ on Gemma-2-2B, causal validation of SAE-feature survival, multilingual SAE feature survival under quantization.

### Cited Findings
- Answered: Gemma-2-2B SAE feature survival under simulated RTN INT8-INT4 — [2606.03002](https://arxiv.org/html/2606.03002). Pruning: [2507.15977](https://arxiv.org/html/2507.15977), [2603.25325](https://arxiv.org/html/2603.25325). Mixed circuits/crosscoders in VLMs: [2603.25035](https://arxiv.org/html/2603.25035). Steering vectors under quantization: [2609.06473](https://arxiv.org/html/2609.06473).
- Partial / adjacent: quant-lens (GPT-2 small, steering transfer partial at 4 bit, poor at 3 bit; unreviewed) — [GitHub](https://github.com/iamartyaa/quant-lens). ActivationLens repo (GPT-2, simulated quantization; real GPTQ/AWQ and Gemma-2 steering listed as future work; reported via search snippet only, not fetched) — [GitHub](https://github.com/ana-lan/activation-lens).
- Other 2025-26 interpretability-under-quantization works (snippets only, content NOT verified beyond abstract-level): "Through a Compressed Lens" (via [ChatPaper](https://chatpaper.com/chatpaper/paper/138884); effect direction varies with method/protocol); [2609.01587](https://arxiv.org/pdf/2609.01587) "Structure of Quantization Damage" (circuit/head-profile drift, patching; PDF unreadable, authors Hu & Ramachandran); [2601.00282](https://arxiv.org/pdf/2601.00282) quantization and self-explanations; [2510.23264](https://arxiv.org/pdf/2510.23264) PAHQ mixed-precision circuit discovery (uses quantization as a tool, not studied as a subject); [2610.06174](https://arxiv.org/pdf/2610.06174) anosognosia probing quantized substrate (title only).
- Multilingual quantization is studied behaviourally only: [2608.09941](https://arxiv.org/html/2608.09941) (4-bit hurts low-resource/non-Latin hardest in edge SLMs; abstract-level via snippet), [2608.11786](https://arxiv.org/pdf/2608.11786) language-conditional dequantization, [EACL 2026 long.223](https://aclanthology.org/2026.eacl-long.223.pdf) calibration language effects, [2611.24043](https://arxiv.org/html/2611.24043v1) pilot finds low-resource-hit-harder intuition "not supported in aggregate" for Hausa/Swahili translation (conflict with 2608.09941; unresolved). No internal-representation/SAE-level multilingual quantization paper found.
- SAE transfer after fine-tuning: Kissane 2024 (base->chat) and Transfer via model stitching [2506.06609](https://arxiv.org/html/2506.06609v3); EACL 2026 Findings 96 reports ~5-10% degradation of base SAEs on chat data (via search snippet; [PDF](https://preview.aclanthology.org/ingest-eacl/2026.findings-eacl.96.pdf)).

### Inferences
- Gap statement that appears safe given searches: "no prior work tests Gemma Scope SAE features under real GPTQ quantization across many languages with a causal check." Needs a final re-search before claiming novelty, since search coverage is limited and arXiv IDs 2607-2611 are recent.
- Duan's note that "Perplexity can miss..." is the paper to position against; Gemma-2-2B overlap means the contribution must be the real-quantizer, multilingual and causal parts.

### Gaps
- Did not read bodies of 2609.01587, 2608.09941, 2611.24043, 2608.11786, 2610.06174, 2601.00282; descriptions are snippet-level. Did not search other fine-tuning-transfer work (e.g., LoRA/SAE) or distillation interpretability beyond Kissane. Elluru/Borobia/Bhandari/Chang text was read via summarising fetcher; verify quotes in PDFs before putting in a paper.
