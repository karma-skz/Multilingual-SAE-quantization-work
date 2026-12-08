# Open questions in 2024-2026 literature on multilingual behaviour of quantized LLMs and multilingual mechanistic interpretability

Date of research: 2026-12-07. Method: arXiv abstract/HTML pages and ACL Anthology fetched directly (quotes below come from fetched page text, via a summarising fetch tool, so treat quotes as "verified against fetch output, re-check against PDF before putting in a paper"). Items marked UNVERIFIED were not read at source.

Citation-ID correction: arXiv 2604.05090 is Verma et al., "Multilingual Language Models Encode Script Over Linguistic Structure" (it does match the brief: Gemma-2-2B + Llama-3.2-1B, matched random controls, FLORES+). Do not confuse with other IDs.

## Q1. Which mechanistic/causal questions about WHY quantization hurts some languages more are explicitly open?

### Takeaway
No paper I found explains the mechanism causally. Behavioural papers report the pattern and speculate (script/grapheme inventory, calibration bias, data size, layer-depth of error); the one mechanistic paper on quantization and SAEs (Duan 2606.03002) is monolingual WikiText. The language-feature-level causal question (do quantization errors fall disproportionately on language-specific features/neurons?) appears untested.

### Cited Findings
- Marchisio et al. (2407.03211, Command R/R+ and Aya 23): "A relationship with language is apparent" (Sec 4.3) but mechanism not explained; training mixtures are unreleased so "a definitive relationship between data set size and downstream performance cannot be determined"; non-Latin-script languages "are more harmed on average" with no cause established. On language confusion under quantization: "More research is needed to understand this." They also raise, untested, whether lower precision affects ability to keep a desired output language. — [arXiv 2407.03211v2](https://arxiv.org/html/2407.03211v2)
- Marie & Fujita (2508.20893, "The Uneven Impact of Post-Training Quantization in Machine Translation", 55 languages, 5 LLMs 1.7B-70B): "An intra-model asymmetry emerges when compression interacts with high-entropy Indic scripts" - reported, no mechanism; they "observe this strong inverse-performance law" without causal account; tokenization is not analysed. Limitations hypothesis (not tested): calibration "biases the learned scale factors toward short, well-formed sentences and Latin-based scripts" and "low-resource languages with divergent grapheme inventories (e.g., Malayalam and Amharic) may receive suboptimal quantization ranges." Future work: activation/KV-cache quantization, domain-specific calibration. — [arXiv 2508.20893v1](https://arxiv.org/html/2508.20893v1)
- Thomas (arXiv 2608.11786, "Language-Conditional Dequantization", single author, INT3 GPTQ, Qwen2.5-3B and Llama-3.2-3B): measures "2-4x larger perplexity degradation on non-English languages than on English"; attributes a perplexity-accuracy disconnect to depth of damage ("early-depth errors (Llama) propagate and resist local correction, while late-depth errors (Qwen) do not"), supported by a layer-restricted LCD variant. Fetched page showed no limitations section. Note: this is a repair method, correlational on mechanism, and INT3 (not INT4/6). — [arXiv 2608.11786](https://arxiv.org/abs/2608.11786)
- Chimoto et al. (2601.18306, EACL 2026 long.223): GPTQ is "acutely sensitive to the calibration distribution", linked to inverse-Hessian differences but "correlations ... rather than ... a full causal mechanism"; Swahili (GPTQ) and French (AWQ) regressions with non-English calibration are explained by narrower activation ranges and "may result in poor representation of critical outliers" (hedged, untested). Their own experiments do not isolate script. — [arXiv 2601.18306](https://arxiv.org/html/2601.18306)
- Ahmadian et al. 2305.19268 (NeurIPS 2023): outlier dimensions depend on pre-training optimisation choices (weight decay, clipping, dropout, precision), "not an inherent product of scale." Not multilingual; relevant only as a candidate mechanism (outliers). UNVERIFIED beyond abstract/slides. — [arXiv 2305.19268](https://arxiv.org/pdf/2305.19268)
- Singh & Sajjad (arXiv 2508.16785, IJCNLP-AACL 2025 long.123, "Interpreting the Effects of Quantization on LLMs"): monolingual; 4/8-bit; effect on redundancy varies by model (Phi-2 vs Llama-2-7B), calibration impact minor, dead neurons stable. Nothing multilingual found; my brief's "neuron redundancy" framing matches but the paper is not about languages. — [arXiv 2508.16785](https://arxiv.org/abs/2508.16785v2)
- Kurz et al. (arXiv 2408.14398, TACL 2026 1.9) on pruning (not quantization): calibrating on the target language minimises pruning error but "does not always lead to better downstream task performance"; pruning "does not reliably keep language-specific neurons intact" and introduces LAPE noise. Closest analogue for neuron-level compression analysis; quantization analogue not found. (Search-summary level; UNVERIFIED against paper text.) — [arXiv 2408.14398](https://arxiv.org/html/2408.14398v4)
- Tokenizer fertility x quantization: I found no paper testing the interaction. Fertility correlates with performance generally (MEGA 2303.12528, Token Tax 2509.05486; search-summary level only, UNVERIFIED). — [MEGA](https://arxiv.org/pdf/2303.12528), [Token Tax](https://arxiv.org/html/2509.05486v1)

### Inferences
- The gap "does quantization error concentrate on language-specific features/neurons, and does restoring them recover the language gap?" is not stated verbatim as future work anywhere I found, but is the natural joint of Marchisio's "relationship with language ... apparent" (unexplained), Marie's grapheme-inventory hypothesis (untested), Chimoto's outlier hypothesis (untested), and Duan's "causal validation as the next step."
- Script/fertility/data-size are confounded in all behavioural studies; none controls them jointly.

### Gaps
- No paper tests quantization damage specifically at language-specific SAE features or LAPE neurons. Absence-of-evidence from limited search (about 25 tool calls); not exhaustive.
- Tang et al. 2402.16438 (language-specific neurons) not fetched; Kojima et al. (2404.02431, NAACL 2024 long.384) only via search summary.

## Q2. Which findings are reported as unexplained?

### Takeaway
Several explicit "unexplained" items: Japanese W8 boost, quantization sometimes helping, language confusion, Indic collapse, calibration oddities (French improves when calibrated on Bengali), INT7 perplexity improving, sibling-language transfer not predicted by linguistic closeness.

### Cited Findings
- "Curiously, there is an initial 7.4% boost for Japanese with W8"; humans prefer quantized Japanese outputs on Dolly; "Occasionally, quantization brings benefits" - none explained. — [2407.03211v2](https://arxiv.org/html/2407.03211v2)
- Language confusion under quantization: "More research is needed to understand this." — [2407.03211v2](https://arxiv.org/html/2407.03211v2)
- French "scores even slightly improve under Q2_K when calibrated on Bengali"; BnB collapse on Indic pairs for Llama-3.1-8B reported without explanation. — [2508.20893v1](https://arxiv.org/html/2508.20893v1)
- Calibration-language transfer: gains carry to sibling languages but magnitude is not reliably predicted by linguistic closeness; sensitivity "varies with bit-width, target language, and task difficulty" (Waskito, Wicaksono, Aji, Wibowo, Findings of IJCNLP-AACL 2026, findings-aacl.9; abstract only read). — [ACL Anthology](https://aclanthology.org/2026.findings-aacl.9/)
- Duan (arXiv 2606.03002, "Perplexity Can Miss SAE Feature Damage Under Quantization"; Gemma-2-2B Gemma Scope layer 12 width 16,384 residual SAE; Pythia-70M; WikiText-2 only): INT7 perplexity improves (-5.65%) yet 18.7% of SAE features degrade; INT6 +3.99% perplexity but nearly half of features lose strong alignment. Quote: "we do not establish the mechanism"; INT7 as "mild regularization" is a possibility only. Limitations: "focus on feature-level correlation and perplexity rather than downstream tasks or causal interventions"; "view causal validation as the next step". No multilingual experiments. — [arXiv 2606.03002](https://arxiv.org/html/2606.03002v2)
- Verma et al. (2604.05090): language-switching in generations makes perplexity look better ("the latter corresponds to language switching rather than improved modeling"); "only-unshuffled neurons produce much weaker effects and often reduce perplexity." Limitations: compact models only; scale effects are "an important direction for future work". — [arXiv 2604.05090v1](https://arxiv.org/html/2604.05090v1)
- Deng et al. (2505.05111, ACL 2025 main): ablating language-specific SAE features mainly degrades one language; some languages need multiple features, joint ablation larger than individual (abstract). — [arXiv 2505.05111](https://arxiv.org/abs/2505.05111)
- Chou et al. (2507.13410, Gemma-2-2B/9B, Gemma Scope 16k): limitations quoted: "all experiments are conducted exclusively on the Gemma model family"; attribution analyses "remain correlational" and direction of influence "is not conclusively established." No quantization discussion. — [arXiv 2507.13410v2](https://arxiv.org/html/2507.13410v2)
- Andrylie et al. (2507.11230, SAE-LAPE): features in middle-to-late layers, affect multilingual performance and output language; abstract only, no limitations seen. — [arXiv 2507.11230](https://arxiv.org/abs/2507.11230)

### Inferences
- The Verma finding (ablation can reduce perplexity via language switching) and Duan finding (perplexity can improve while features degrade) both say perplexity alone misleads; this supports reporting per-sentence loss plus language-ID of generations.

### Gaps
- Alghussin 2026: could not locate; UNVERIFIED/possibly mis-attributed. A search on the name returned Duan 2606.03002 and Borobia 2603.25325 (pruning and SAE features, Gemma 2 2B), not an Alghussin paper.
- Kojima 2024 and Tang 2024 limitations not read.

## Q3. Which could be tested with Gemma-2-2B, Gemma Scope L12 16k, GPTQ INT4/INT6, 27 FLORES-200 languages, feature group ablation/restoration with matched controls, per-sentence losses, one 11 GB GPU, ~3 weeks?

### Takeaway
Feasible and well-aligned: the design reuses Duan's exact SAE setup (Gemma-2-2B, L12, 16,384) and adds the missing multilingual and causal dimensions. Candidate tests below; all are my inferences, not claims from the literature.

### Cited Findings
- Setup precedent: Duan 2606.03002 uses Gemma Scope canonical residual SAE L12 width 16,384 on Gemma-2-2B with INT8-INT4 quantization. — [arXiv 2606.03002](https://arxiv.org/html/2606.03002v2)
- Matched-random-control perplexity on FLORES+ with language-feature ablation and Gemma-2-2B (Appendix G.5): Verma et al. — [arXiv 2604.05090v1](https://arxiv.org/html/2604.05090v1)
- Gemma Scope: JumpReLU SAEs on Gemma 2 2B/9B, CC-BY-4.0. — [arXiv 2408.05147](https://arxiv.org/pdf/2408.05147)

### Inferences (candidate experiments, ordered by fit to open questions)
1. Language-feature damage: per language, define language-feature group (Deng monolinguality metric or SAE-LAPE), measure FP vs INT4/INT6 feature activation drift/alignment (Duan-style) on language-feature group vs size-matched random and frequency-matched control groups; test whether drift ranks languages the same as per-language loss degradation. Directly addresses "why some languages degrade more" and extends Duan to multilingual. Cheap (activation extraction only).
2. Causal restoration: in the quantized model, patch the FP-model L12 SAE reconstruction (or just the language-group features) back in; measure fraction of per-language loss gap recovered vs matched control group. Addresses Duan's "causal validation as next step" and Thomas's layer-depth claim (single layer L12 only; cannot test depth, flag as limitation).
3. Ablation in FP vs quantized: does ablating language features hurt the quantized model less/more (is the language machinery already damaged)? Use per-sentence losses and LID of greedy outputs to separate real degradation from language switching (Verma's confound).
4. Covariate regression: per-language degradation vs script, tokenizer fertility (tokens/char), pretraining proxy, calibration-language membership. Addresses Marchisio/Marie confounds; fertility x quantization is untested in literature found. Calibration-membership contrast needs an artifact calibrated without the language (the 27-language pool means all languages are in-pool; a held-out or English-only calibration artifact would be a ~hours of GPTQ on 2B model, feasible on 11 GB).
5. INT6 vs INT4 non-monotonicity (Duan's INT7 improvement): check per-language whether any language improves, linking to Marchisio's unexplained Japanese W8 boost.
- Not feasible/out of scope: layer-depth sweep with Gemma Scope only at L12 unless more SAEs downloaded (Gemma Scope has all layers for 2B, so extra layers are feasible but increase cost); downstream tasks; larger models.

### Gaps
- Compute/time estimates are my own, not sourced. SAE trained on FP activations is applied to quantized activations; Gupte et al. 2507.15977 ("On the transferability of SAEs for interpreting compressed models", seen in search only, UNVERIFIED) is the relevant prior on that transfer assumption.

## Q4. Has any 2026 paper already answered them?

### Takeaway
Partly adjacent, none head-on. As of my search, no 2026 paper tests language-specific SAE features under quantization with causal restoration. Closest: Duan 2606.03002 (SAE feature damage, no languages), Verma 2604.05090 (language units, no quantization), Thomas 2608.11786 (language-conditional repair, no SAE mechanism), Waskito AACL 2026 and Chimoto EACL 2026 (calibration language, behavioural).

### Cited Findings
- See Q1-Q2 entries for each. Additional 2026 items: Nguyen et al. 2609.04808 "Recurrence Is Not Enough" (Gemma 2 2B IT and Gemma 3 4B IT): of more than 20 recurring translation features, only one per model reliably improves COMET when amplified and degrades when ablated; "feature recurrence can overstate cross-lingual transfer." Cautions that language-feature overlap is weak evidence of causal role; no quantization. — [arXiv 2609.04808](https://arxiv.org/html/2609.04808)
- Wong, Sajjad, Siddique, LangFIR 2604.03532: language-specific SAE features from monolingual data, random-token filtering of language-agnostic features; steering; no quantization. Useful as a feature-selection method (random-token filter ~ control). — [arXiv 2604.03532](https://arxiv.org/abs/2604.03532)
- Borobia et al. 2603.25325: pruning reshapes SAE features across Gemma 3 1B, Gemma 2 2B, Llama 3.2 1B (via search summary only, UNVERIFIED). — [arXiv 2603.25325](https://arxiv.org/pdf/2603.25325)
- ICML 2026 "Sparse Autoencoder Feature Unlearning is Shallow: Lessons from Monolingual Features" appeared in search; contents not read, UNVERIFIED. — [ICML](https://icml.cc/virtual/2026/79412)

### Inferences
- Novelty window exists but is shrinking; re-run a search on "quantization" + "SAE" + "multilingual" immediately before submission. Cite Duan as direct predecessor and Verma/Nguyen for the language-switch and non-transfer caveats.

### Gaps
- Search tool is US-only snippet-based; coverage not exhaustive. Singh & Sajjad confirmed non-multilingual. Alghussin unlocated.
