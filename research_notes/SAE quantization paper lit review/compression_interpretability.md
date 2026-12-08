# How model compression affects interpretable internal features (SAE features, circuits): prior and concurrent work, 2023 to Dec 2026

Scope: work the student paper (language-selective Gemma Scope SAE features under RTN/GPTQ weight-only fake quantization; survival vs. fingerprint dissociation; ablation and restoration; BOS bug in Duan 2026) may be missing. Already cited by the authors: Duan 2026 (2606.03002), Borobia et al. 2026 (2603.25325), Hoang et al. 2026 (2607.24645), Chang et al. EMNLP 2025, Vaidyanathan et al. 2026. Search date: 2026-12-05. Overlap ratings: high, medium, low.

Verification note: entries marked [verified] had their arXiv abstract page fetched in this session. Entries marked [search-snippet] were seen only in search results. Entries marked [known, ID from search] are well-known papers whose IDs appeared in search results but whose abstract pages I did not open.

## Q1. Other work on SAE features, circuits, or probes surviving quantization, pruning, or distillation

### Takeaway
No paper found replicates the student paper's core contribution: a language-selective SAE feature set under weight-only RTN and GPTQ, with an activation-survival vs. output-fingerprint dissociation, causal ablation, and FP-activation restoration. The closest are (a) Gupte et al. 2025 (SAE transferability to compressed models, an uncited direct precursor), (b) Borobia et al. 2026, whose abstract already makes the "geometric survival does not predict causal importance" dissociation claim for pruning (already cited, but the paper's novelty framing has to account for it), and (c) a cluster of Oct-Nov 2026 preprints arguing that "perplexity or accuracy hides mechanistic damage" under pruning, distillation, and activation quantization. That cluster weakens any novelty claim built only on the "perplexity misses damage" framing.

### Cited Findings

**HIGH overlap**
- **Gupte, Chhabra, Khalili. "On the transferability of Sparse Autoencoders for interpreting compressed models." arXiv 2507.15977 (Jul 2025, cs.LG preprint, no venue listed) [verified].** An SAE trained on the original model can interpret the compressed model with only a slight loss compared with an SAE trained on the compressed model. Pruning the original SAE matches training a new SAE on the pruned model. The abstract cites pruning and quantization as motivation; which methods the experiments used was not visible on the abstract page. — [arXiv 2507.15977](https://arxiv.org/abs/2507.15977)
  - Implication: this is the earliest direct precursor to the authors' "frozen FP SAE applied to a quantized model" setup and appears uncited. Cite it as the origin of the "reuse the FP SAE on the compressed model" question. The student paper differs because it measures feature-level identity and function, not aggregate reconstruction.
- **Borobia, Seguí-Mas, Tormo-Carbó. arXiv 2603.25325 (Mar 2026, preprint) [verified; already cited].** The abstract states that "geometric feature survival does not predict causal importance" and calls this a dissociation with implications for interpretability under compression. It also reports that rare (low-firing) features survive pruning better and that Wanda preserves feature structure up to 3.7x better than magnitude pruning. — [arXiv 2603.25325](https://arxiv.org/abs/2603.25325)
  - Implication: the dissociation idea already exists for pruning. The student paper should present its contribution as extending the dissociation to quantization, at the level of a feature's output-effect fingerprint rather than geometry, with a causal (ablation + restoration) test. It should not claim to be first to report such a dissociation.
- **Duan. "Perplexity Can Miss SAE Feature Damage Under Quantization." arXiv 2606.03002 v2 (Jun 2026, submitted to TMLR) [verified; already cited].** RTN INT8 to INT4 on Pythia-70M and Gemma-2-2B. A frozen SAE encodes FP and quantized activations, and survival is measured by Pearson correlation. On Gemma-2-2B, INT7 improves perplexity yet degrades 18.7% of active features. 51.3% of active Gemma features survive at INT6. Survival is predictable (AUC 0.92-0.97; peak activation is the strongest predictor). RTN and matched-perplexity magnitude pruning damage the same features (Jaccard 0.79-0.86). — [arXiv 2606.03002](https://arxiv.org/abs/2606.03002)
  - Note: an earlier HTML version was titled "How Quantization Changes Interpretable Features: A Sparse Autoencoder Analysis of Language Models" ([html v1](https://arxiv.org/html/2606.03002v1)). Cite the current title and note the version.

**MEDIUM overlap**
- **Gupte, Zhang, Khalili. "When Pruning Meets Interpretability: Preserving Sparse Autoencoder Robustness in LLMs." arXiv 2608.25941 (Aug 2026) [verified].** For a fixed SAE, pruning damage is governed by a covariance-weighted "perturbation energy." Activation-aware pruning (Wanda, SparseGPT) preserves SAE behavior better than magnitude pruning. Middle layers are the most sensitive. Four architectures; quantization is not covered. — [arXiv 2608.25941](https://arxiv.org/abs/2608.25941)
  - Implication: this offers a theoretical lens (activation-covariance-weighted perturbation) that parallels GPTQ vs. RTN, since GPTQ is also activation-aware. The authors could use it to explain any GPTQ vs. RTN differences.
- **Faumi, Sumanathilaka. "Mechanistic Failure Modes of Weight Pruning in Transformer Language Models." arXiv 2610.37126 (Oct 2026) [verified].** GPT-2 IOI circuit under magnitude and random pruning of heads and neurons. Pruning 30% of neurons by magnitude leaves all 26 circuit heads intact but flips the sign of name-mover contributions (17.7% accuracy). Perplexity ranks this model as less damaged than random head pruning (74.6 vs. 140.1). The authors argue that output metrics and structural checks both miss mechanistic damage. — [arXiv 2610.37126](https://arxiv.org/abs/2610.37126)
  - Implication: this is concurrent support for "components present but function changed", the mirror image of the student finding ("activations changed, function or identity preserved"). Cite it as complementary.
- **Faumi, Sumanathilaka. "What Survives Distillation? A Mechanistic Interpretability Study of GPT-2 and DistilGPT-2." arXiv 2610.37157 (Oct 2026) [verified].** Uses CKA, logit lens, attention decomposition, SAE feature statistics, and activation patching. The IOI circuit collapses (35.2% vs. 94.8%). The Greater-Than circuit survives (87.7%) through a functional remapping of teacher layer 9 to student layer 4. — [arXiv 2610.37157](https://arxiv.org/abs/2610.37157)
- **Elluru et al. "Mechanistically Interpreting Compression in Vision-Language Models." arXiv 2603.25035 (Mar 2026) [verified].** Causal circuit analysis plus crosscoder feature comparison under pruning and quantization in VLMs. Pruning preserves circuit structure but rotates and attenuates features. Quantization changes circuits more at a high level but leaves surviving features better aligned. The abstract does not state the quantization scheme. — [arXiv 2603.25035](https://arxiv.org/abs/2603.25035)
  - Implication: this is the closest "crosscoder or model diffing applied to compression" work, but for VLMs. Its finding that quantized features stay better aligned is broadly consistent with the student's high fingerprint identifiability.
- **Kissane, Krzyzanowski, Conmy, Nanda. "SAEs (usually) transfer between base and chat models." LessWrong/Alignment Forum post (2024) [search-snippet].** Base SAEs spliced into chat models (Mistral-7B, Qwen1.5-0.5B) give CE loss similar to chat SAEs. Transfer fails on outlier-norm activations such as BOS. Gemma v1 2B is an exception because its base and chat weights diverge far more. — [LessWrong](https://www.lesswrong.com/posts/fmwk6qxrpW8d4jvbd/saes-usually-transfer-between-base-and-chat-models)
  - Implication: this is the standard citation for "frozen SAE on a modified model", and it explicitly flags BOS and outlier-norm tokens as a failure point for SAE transfer. That directly supports the student's BOS argument. Authors are from memory; verify the author list on the post.
- **EACL 2026 Findings paper on base-SAE transfer to chat models (2026.findings-eacl.96) [search-snippet only; PDF returned 404 when fetched].** Per the search snippet, base SAEs reconstruct comparably on base and chat models, with 5-10% degradation on chat data and features that drift to fire on harmful instructions. — [ACL Anthology preview](https://preview.aclanthology.org/ingest-eacl/2026.findings-eacl.96.pdf)
  - Unverified: title and authors not confirmed. Check the Anthology page before citing.
- **Yu, Ye, Wang, Zou. "Understanding On-Policy Distillation: A Mechanistic Interpretability Perspective via Sparse Crosscoders." arXiv 2609.35210 (Sep 2026) [verified].** Crosscoders across student and teacher show that OPD creates no new features and transfers none of the teacher's own features. It reweights shared features: more than 98% of frequent features keep their firing rates within 20% of the original. — [arXiv 2609.35210](https://arxiv.org/abs/2609.35210)
  - Implication: this is evidence that compression or distillation acts through re-weighting existing features rather than destroying them. Thematically it supports "features are identifiable, but their activations have shifted".

**LOW overlap (adjacent)**
- **Sathyanarayanan, Xu. "Perplexity Ranks Activation Quantisers but Understates What They Remove." arXiv 2609.23125 (Sep 2026; v2 Nov 2026) [verified].** Four-bit activation quantization: a 6-16% perplexity rise corresponds to a 10-23% drop in QA accuracy, mostly on rare facts. Recommends full-width Hadamard rotation. No SAEs. — [arXiv 2609.23125](https://arxiv.org/abs/2609.23125)
- **Singh, Dadwhal, Vedak. "Saying, Not Knowing: Aggressively GGUF-Quantized Small Language Models Still Write Rare Words They Can No Longer Define." arXiv 2610.04403 (Oct 2026) [verified].** 27 GGUF artifacts from 13 families. WikiText-2 perplexity does not reveal semantic loss. No SAEs. — [arXiv 2610.04403](https://arxiv.org/abs/2610.04403)
- **CircuitKIT, arXiv 2607.19317 (2026) [search-snippet].** Circuit-guided compression. Ablation faithfulness of the circuit selector predicts retention under quantization; patch faithfulness does not. — [arXiv 2607.19317](https://arxiv.org/pdf/2607.19317)
- **Liu, Deng. "What Does a Sparse Autoencoder Feature Do? A Weight-Based Account." arXiv 2601.22447 (Jan 2026; v2 Nov 2026; listed as NeurIPS 2026) [verified].** Weight-based (activation-free) characterization of SAE features on Gemma-2 and Llama-3.1, validated with targeted ablation. It distinguishes input-oriented from output-oriented features. — [arXiv 2601.22447](https://arxiv.org/abs/2601.22447)
  - Implication: this is methodological support for identifying features by output effect or weights (the "fingerprint") rather than by activations. Worth citing in the methods section.
- **"Can Large Language Models Still Explain Themselves? Investigating the Impact of Quantization on Self-Explanations." arXiv 2601.00282 [search-snippet; authors not verified].** — [arXiv 2601.00282](https://arxiv.org/pdf/2601.00282)
- **"Transferring (Linear) Features Across Language Models With Model Stitching." arXiv 2506.06609 [search-snippet].** Cites Kissane et al. for SAE transfer to study post-training. — [arXiv 2506.06609](https://arxiv.org/html/2506.06609v3)
- **Crosscoder model diffing (Anthropic Transformer Circuits, 2025; Dedicated Feature Crosscoders, arXiv 2602.11729).** These diff base vs. fine-tuned models and models with different architectures; none applies to quantization. — [Transformer Circuits](https://transformer-circuits.pub/2025/crosscoder-diffing); [arXiv 2602.11729](https://arxiv.org/abs/2602.11729)
- **Unidentified "Feature survival under weight pruning: Sparse autoencoder diagnostics for compressed language models", Neurocomputing (ScienceDirect PII S0925231226022241) [search-snippet only; fetch returned 403].** The search snippet says it finds that low-firing features survive pruning geometrically and that it includes exploratory int8/int4 quantization probes. — [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0925231226022241)
  - Uncertain: the title and findings closely match Borobia et al. 2603.25325, so this may be its journal version. If it is, the journal version apparently adds INT8/INT4 quantization probes, which would raise its overlap to HIGH for the quantization claim. The authors must check this article directly.

### Inferences
- **No full scoop found.** No identified work combines (i) language-selective features, (ii) GPTQ in addition to RTN, (iii) an output-effect fingerprint identity test, (iv) per-language causal ablation across 27 languages, and (v) FP-activation restoration showing that feature activations explain only about 2.6% of the loss gap. The restoration result is the most distinctive contribution and should be foregrounded.
- **"Perplexity misses internal damage" is now crowded.** Duan, Faumi and Sumanathilaka (pruning and distillation), Sathyanarayanan and Xu, and Singh et al. all make this point in 2026, so the paper should not rest its novelty on it.
- **The dissociation claim needs careful framing relative to Borobia.** Borobia's dissociation is "geometric survival does not predict causal importance" (survival vs. importance). The student's is "activation survival is low while functional identity is high" (survival vs. identity), plus the finding that importance rises under quantization. State that difference explicitly.
- **The Neurocomputing item is the largest unresolved scoop risk.** If it adds INT4 quantization probes to Borobia's analysis, it overlaps more than anything else found.

### Gaps
- Could not fetch the Neurocomputing article or the EACL 2026 Findings paper, so their titles, authors, and contents are unverified.
- Could not confirm which compression methods the 2507.15977 experiments used (possibly pruning only).
- Did not find Hoang et al. 2607.24645 or Vaidyanathan et al. 2026 in searches; they were not re-verified because the authors already cite them.
- No work found on language-specific neurons or SAE features under quantization. The search tool reported none, but coverage is not exhaustive.

## Q2. Mechanistic analyses of quantization damage: outliers, massive activations, attention sinks, and Gemma's BOS dependence

### Takeaway
There is solid published evidence that Gemma-2 (2B and 9B) needs BOS: its massive activations appear only when BOS is present, and dropping BOS worsens perplexity and can collapse long-context performance. Separately, quantization papers show that BOS and other sink tokens carry the outliers that dominate low-bit error. Together these explain Duan's inflated perplexity (458 vs. 16) and deflated survival, and the student paper should cite them.

### Cited Findings
- **Gallego-Feliciano et al. (authors per memory; verify). "A Refined Analysis of Massive Activations in LLMs." arXiv 2503.22329 (2025) [search-snippet].** In Gemma-7B, Gemma-2-2B, and Gemma-2-9B, massive activations appear only when BOS is included. Gemma-3 keeps reduced massive activations without BOS. Excluding BOS worsens perplexity across all Gemma models. — [arXiv 2503.22329](https://arxiv.org/pdf/2503.22329)
  - **HIGH relevance to the BOS finding.** This is the most direct citation for "omitting BOS breaks Gemma-2".
- **Barbero et al. (verify authors). "Why do LLMs attend to the first token?" arXiv 2504.02732 (2025) [search-snippet].** Removing BOS at inference hurts Gemma 7B, and the RULER long-context score drops from 82.57% to 0.00%. Models trained with BOS rely on it to form the attention sink. — [arXiv 2504.02732](https://arxiv.org/abs/2504.02732)
- **"Garbage Attention in Large Language Models: BOS Sink Heads and Sink-aware Pruning." arXiv 2601.06787 (Jan 2026) [search-snippet].** Cites the degradation when BOS is omitted. In Gemma-3-4B, single BOS-sink heads can be ablated with negligible loss. — [arXiv 2601.06787](https://arxiv.org/abs/2601.06787)
- **Delisle, Tan. "Massive Activations Confound Sparse Autoencoders." arXiv 2611.13548 (Nov 2026) [verified].** Massive activations can place up to 99.9% of activation variance on PC1. This confounds SAE variance-explained and ablation metrics and makes top features inconsistent across runs (top-50 sharing 4-39.5%, rising to 73-99.5% after PC1 removal). The abstract does not say whether Gemma or BOS is discussed. — [arXiv 2611.13548](https://arxiv.org/abs/2611.13548)
  - **MEDIUM-HIGH relevance:** this is concurrent evidence that massive (BOS-linked) activations distort SAE-based measurements. It supports the student's argument that BOS handling changes SAE survival statistics, and it suggests checking whether the paper's own survival metrics should exclude the BOS position.
- **Kissane et al. 2024 (above):** SAE transfer fails on outlier-norm activations such as BOS. — [LessWrong](https://www.lesswrong.com/posts/fmwk6qxrpW8d4jvbd/saes-usually-transfer-between-base-and-chat-models)
- **IntactKV (ACL Findings 2024, arXiv 2403.01241) [search-snippet].** Huge outliers occur at [BOS] and a few initial tokens ("pivot tokens") in particular channels, linked to attention sinks. Keeping their KV cache at full precision improves quantization. — [arXiv 2403.01241](https://arxiv.org/pdf/2403.01241); [ACL Anthology](https://aclanthology.org/2024.findings-acl.460.pdf)
- **PrefixQuant, arXiv 2410.05265 [search-snippet].** A few outlier tokens out of 2048 account for most 4-bit quantization error. Prefixing them confines the outliers. — [arXiv 2410.05265](https://arxiv.org/abs/2410.05265)
- **CushionCache, arXiv 2406.12016; KVSink, arXiv 2508.04257 [search-snippet].** Sink-prefix and sink-preservation methods for activation and KV quantization. — [arXiv 2406.12016](https://arxiv.org/pdf/2406.12016); [arXiv 2508.04257](https://arxiv.org/html/2508.04257v1)
- **"Attention Sinks and Compression Valleys in LLMs are Two Sides of the Same Coin." arXiv 2510.06477 [search-snippet].** — [arXiv 2510.06477](https://arxiv.org/pdf/2510.06477)
- Foundational papers [known, ID from search]: these were not re-fetched; IDs from memory. Sun et al., "Massive Activations in Large Language Models" (arXiv 2402.17762, COLM 2024); Bondarenko et al., "Quantizable Transformers: Removing Outliers by Helping Attention Heads Do Nothing" (arXiv 2306.12929, NeurIPS 2023); Xiao et al., "Efficient Streaming Language Models with Attention Sinks" (arXiv 2309.17453, ICLR 2024); Dettmers et al., "LLM.int8()" (arXiv 2208.07339, NeurIPS 2022). Check these IDs before citing.

### Inferences
- The BOS bug in Duan is not a quirk. It is predicted by published Gemma-2-specific evidence (2503.22329). Citing it turns "they forgot BOS" into "they violated a known Gemma-2 requirement", which makes the critique stronger and less adversarial.
- Because quantization error concentrates on BOS and sink tokens (IntactKV, PrefixQuant), the student paper should state whether its survival and fingerprint statistics include or exclude the BOS position. Delisle and Tan suggest that massive activations can dominate SAE metrics.
- These works concern activation or KV quantization. The student uses weight-only quantization, so the link is that weight error is amplified at the outlier positions. Say this explicitly rather than implying a direct equivalence.

### Gaps
- I did not verify whether Delisle and Tan analyze Gemma or Gemma Scope.
- I found no paper that studies weight-only quantization error concentrating at the BOS position specifically for Gemma-2.

## Q3. Activation-level similarity vs. functional or causal similarity (support for the "dissociation" claim)

### Takeaway
A well-established line of work shows that representational similarity metrics (especially CKA) can diverge from functional similarity. Recent compression-specific work (Borobia; Faumi and Sumanathilaka; Liu and Deng) gives compression-domain precedents. Together these support the student's dissociation claim and show it is not unprecedented.

### Cited Findings
- **Davari et al. "Reliability of CKA as a Similarity Measure in Deep Learning." ICLR 2023 (arXiv 2210.16156) [search-snippet].** CKA can be manipulated without substantial change in functional behavior. — [ICLR 2023](https://iclr.cc/virtual/2023/poster/12037); [arXiv 2210.16156](https://arxiv.org/pdf/2210.16156v2.pdf)
- **Csiszárik et al. "Similarity and Matching of Neural Network Representations." NeurIPS 2021 (arXiv 2110.14633) [search-snippet].** High CKA does not imply functional similarity measured by model stitching, and functional similarity can persist while CKA drops. — [arXiv 2110.14633](https://arxiv.org/pdf/2110.14633)
- **Klabunde et al. "Similarity of Neural Network Models: A Survey of Functional and Representational Measures." arXiv 2305.06329 [search-snippet].** Notes how little work has examined the relationship between representational and functional measures. — [arXiv 2305.06329](https://arxiv.org/pdf/2305.06329)
- **Bo et al. arXiv 2411.14633 [search-snippet].** Some widely used representational similarity metrics may not map onto functional behavior. — [arXiv 2411.14633](https://arxiv.org/pdf/2411.14633v2)
- **Kornblith et al. "Similarity of Neural Network Representations Revisited." ICML 2019 (arXiv 1905.00414).** The CKA origin paper. — [arXiv 1905.00414](https://arxiv.org/pdf/1905.00414)
- **"Grounding Functional Similarity by Invariance-Aware Model Stitching." arXiv 2505.20142 [search-snippet].** — [arXiv 2505.20142](https://arxiv.org/pdf/2505.20142)
- **Compression-domain precedents:** Borobia et al. ("geometric survival does not predict causal importance") — [arXiv 2603.25325](https://arxiv.org/abs/2603.25325). Faumi and Sumanathilaka (heads intact but name-mover contributions flip sign; the distilled GT circuit survives through remapping) — [arXiv 2610.37126](https://arxiv.org/abs/2610.37126); [arXiv 2610.37157](https://arxiv.org/abs/2610.37157). Liu and Deng (weight-based rather than activation-based feature roles) — [arXiv 2601.22447](https://arxiv.org/abs/2601.22447).

### Inferences
- The student's "13% survival vs. 99.7% fingerprint identifiability" is a feature-level instance of the CKA-vs-function divergence. Framing it that way, with Davari et al. and Csiszárik et al. cited, strengthens the claim and shows awareness of the literature.

### Gaps
- No paper found that tests per-feature activation correlation against per-feature causal or output effect under quantization specifically. This remains the student paper's niche.

## Q4. Workshop papers (2025-2026) on this exact topic

### Takeaway
Targeted searches turned up no BlackboxNLP, ACL/EMNLP SRW, or ICLR/NeurIPS interpretability-workshop paper on SAE features under quantization. Most closely related work is arXiv-only preprints from 2025-2026.

### Cited Findings
- The BlackboxNLP 2025 proceedings and shared task (circuit and causal-variable localization) contain no quantization-interpretability paper that I could find. — [BlackboxNLP 2025 proceedings](https://aclanthology.org/2025.blackboxnlp-1.0.pdf); [Shared task findings, arXiv 2511.18409](https://arxiv.org/abs/2511.18409)
- **Multilingual quantization (no feature analysis):** "English K_Quantization of LLMs Does Not Disproportionately Diminish Multilingual Performance" (arXiv 2503.03592) [search-snippet]. — [arXiv 2503.03592](https://arxiv.org/html/2503.03592v3)
  - Related (from memory, unverified here): Marchisio et al., "How Does Quantization Affect Multilingual LLMs?" (EMNLP Findings 2024, arXiv 2407.03211), which reports that non-Latin-script languages are hurt more. Relevant to the student's 27-language setup; verify the ID.
- **Language-specific neuron work (no compression):** Tang et al., "Language-Specific Neurons" (LAPE), arXiv 2402.16438; "Distribution-aware Language Neuron Identification", arXiv 2609.10993. — [arXiv 2402.16438](https://arxiv.org/abs/2402.16438); [arXiv 2609.10993](https://arxiv.org/pdf/2609.10993)

### Inferences
- The intersection of language-selective features and quantization appears unoccupied. That is the strongest positioning hook available.

### Gaps
- I did not browse the full accepted-paper lists for the BlackboxNLP 2026, NeurIPS 2026 MechInterp workshop, or ICLR 2026 workshops. A manual check of those lists, and of OpenReview, is recommended before submission.
- I did not search LessWrong or the Alignment Forum specifically for SAE and quantization posts beyond Kissane et al.
