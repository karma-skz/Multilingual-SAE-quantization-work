# Novelty audit: (A) where quantization damage lives / feature-level restoration, and (B) the BOS protocol correction to Duan et al. 2026

Scope: 2023-2026 literature, checked 7 Dec 2026. "Verified" means the source was fetched or its PDF text was read in this session. Items marked [prior knowledge] are standard references cited from memory and were not re-fetched; check the numbers before quoting them in the paper.

Verdict summary:
- **(A) PARTIALLY KNOWN.** Prior work already establishes that weight-only quantization error builds up in the residual stream across layers, that most of it comes out in late/upper layers, and that restoring FP activations (MLP outputs, gate inputs) in upper layers recovers most of the loss. I found no paper that restores SAE features or language features into a quantized model and measures the share of the gap recovered. So the feature-level negative result (64 language features about 2%, all SAE features about 11%, full residual about 41%) and the multilingual framing look new. The claim that damage "mostly arises in later layers" is a confirmation, not a discovery.
- **(B) Background ESTABLISHED, correction NOVEL but narrow.** Four things are documented: Gemma Scope excludes BOS from training, Gemma-2 depends on BOS for its massive activations, Gemma does badly without BOS, and BOS is the quantization-critical "pivot" token. Nobody has pointed out the missing BOS in Duan et al. The latest arXiv version (v2, 4 Jun 2026) is still uncorrected, and its own tables show the symptom.

---

## Q1. Is it known how quantization error builds up across layers, and which layers or components carry quantization damage?

### Takeaway
Yes, mostly. Two lines of work already show it. The accumulated-error papers (QEP, and "Why do some inputs break low-bit quantization") show that weight-only 3-4-bit damage builds up in activations across layers and comes out late. In the second paper, patching FP upper-layer MLP-output or gate activations recovers about 83-97% of the perplexity gap, while restoring late-layer weights to 16-bit recovers little. The outlier / massive-activation literature names the high-magnitude channels and BOS-sink tokens as the main damage site. No study I found localizes multilingual quantization damage mechanistically: the multilingual papers are behavioral, plus one correction method (LCD).

### Cited Findings
**Layer-wise build-up and activation patching of quantized models (closest prior work to claim A)**
- Setup of arXiv 2506.12044, "Why Do Some Inputs Break Low-Bit LLM Quantization?" (2025): Qwen2.5-7B, Llama3-8B, Mistral-12B and Llama3-70B; 3-4-bit weight-only GPTQ, AWQ, NF and EfficientQAT; 10k FineWeb docs. Errors are strongly shared across methods (mean ρ = 0.82; top-10% Jaccard 0.51 against about 0.05 by chance) — [arXiv 2506.12044](https://arxiv.org/html/2506.12044v1)
- Same paper, late-layer weights: keeping the top 7 layers (18%) of Mistral-12B in 16-bit lowers large-error-set perplexity only from 8.67 to 8.05 (FP = 5.60). The authors conclude that errors "accumulate in activations" rather than coming from late-layer weight precision — [arXiv 2506.12044](https://arxiv.org/html/2506.12044v1)
- Same paper, logit lens: the quantized Mistral-12B departs from FP starting around layer 33 of 40 — [arXiv 2506.12044](https://arxiv.org/html/2506.12044v1)
- Same paper, activation patching of upper layers (Table 3; the recovery percentages are my calculations from the table):
  - MLP down-projection outputs: Mistral-12B AWQ3 8.67 → 6.05 (about 85% of the gap), Llama3-70B 5.25 → 2.73 (about 97%), Llama3-8B 10.68 → 5.95 (about 93%).
  - Gate output alone recovers most of that effect.
  - Patching the up-projection or attention does little.
  - Patching gate inputs works, but restoring gate weights to 16-bit does not (Llama3-8B NF3: 6.53 against 10.45).
  - [arXiv 2506.12044](https://arxiv.org/html/2506.12044v1)
- Same paper, mechanism: large post-RMSNorm activations amplify weight-quantization error, and residual magnitude correlates with error (r between −0.58 and −0.83 across models and methods) — [arXiv 2506.12044](https://arxiv.org/html/2506.12044v1)
- QEP (arXiv 2504.09629, 2025) names error accumulated across layers as the main bottleneck of layer-wise PTQ such as GPTQ, and corrects for it by propagating quantized-input error into each layer's objective — [arXiv 2504.09629](https://arxiv.org/html/2504.09629v1)
- arXiv 2405.14428 (activation spikes in GLU LLMs) found the damage concentrated in a few modules: quantizing only the top-4 modules ranked by activation max/median ratio "significantly degraded" performance, while the middle and bottom groups changed little — [arXiv 2405.14428](https://arxiv.org/pdf/2405.14428)

**Outliers, massive activations and BOS as the damage site**
- IntactKV (Liu et al., ACL Findings 2024, arXiv 2403.01241) finds huge outliers on "pivot tokens" (BOS and a few early frequent tokens) that act as attention sinks. Producing their KV cache losslessly from the FP model reduces the quantized model's error and reportedly makes INT4 weight-only quantization of Vicuna-v1.3-13B lossless on commonsense QA — [arXiv 2403.01241](https://arxiv.org/html/2403.01241v2); [ACL Anthology](https://aclanthology.org/2024.findings-acl.460)
- [prior knowledge] LLM.int8() (Dettmers et al. 2022, arXiv 2208.07339): emergent large-magnitude outlier feature dimensions appear at about 6.7B parameters, and keeping them in fp16 is what preserves performance — [arXiv 2208.07339](https://arxiv.org/abs/2208.07339)
- [prior knowledge] SmoothQuant (Xiao et al., ICML 2023, arXiv 2211.10438): activation outlier channels are what make quantization hard, and the method moves that difficulty into the weights — [arXiv 2211.10438](https://arxiv.org/abs/2211.10438)
- [prior knowledge] Bondarenko et al. (NeurIPS 2023, arXiv 2306.12929, "Quantizable Transformers"): outliers arise from attention heads learning a "no-op", i.e. attending to delimiter or BOS-like tokens — [arXiv 2306.12929](https://arxiv.org/abs/2306.12929)
- [prior knowledge] Sun et al. (COLM 2024, arXiv 2402.17762, "Massive Activations"): a few huge activations, largely at the start token, act as fixed biases and drive attention sinks; zeroing them collapses the model — [arXiv 2402.17762](https://arxiv.org/abs/2402.17762)

**Multilingual quantization**
- Marchisio et al. (EMNLP 2024 Findings, arXiv 2407.03211): automatic metrics underestimate quantization damage, non-Latin-script languages are hit hardest, and the study covers 8B-103B models and 20+ languages. The paper is behavioral, with no mechanistic localization — [arXiv 2407.03211](https://arxiv.org/html/2407.03211); [ACL Anthology](https://aclanthology.org/2024.findings-emnlp.935.pdf)
- Setup of Language-Conditional Dequantization (LCD, Thomas, arXiv 2608.11786v1, Aug 2026): Qwen2.5-3B and Llama-3.2-3B, GPTQ INT3 (g128), calibrated on English C4. Non-English perplexity degradation is 2-4× English. — [arXiv 2608.11786](https://arxiv.org/html/2608.11786v1)
- LCD recovery: per-language rank-2 LoRA corrections recover 70-83% of the perplexity gap for non-Latin languages (averages 72.4% Qwen, 74.4% Llama), but only about 36-54% for French and Spanish. On GlobalMMLU they close only about 28% (Qwen) and 17% (Llama) of the gap. — [arXiv 2608.11786](https://arxiv.org/html/2608.11786v1)
- LCD localization: the worst-error modules are o_proj and down_proj, and the worst layers sit late in Qwen (18-30 of 36) but early-to-middle in Llama (7-14 of 28). For Arabic and Japanese the correction subspace is "effectively one-dimensional" (ranks 1, 2 and 4 recover within 0.1 points of each other). — [arXiv 2608.11786](https://arxiv.org/html/2608.11786v1)
- Duan et al. (arXiv 2606.03002) is the only SAE-plus-quantization paper I found. It measures feature survival, not restoration — [arXiv 2606.03002](https://arxiv.org/abs/2606.03002)

### Inferences
- The claim that "damage mostly arises in later layers" is already established by 2506.12044 (logit lens plus upper-layer patching) and by QEP. Present it as a replication on Gemma-2 with GPTQ-4bit across 27 languages, not as a finding. One subtlety: 2506.12044 says the damage is carried in late activations built from accumulated upstream error, not in late weights. Our 41% at mid-depth layer 12 (of 26 in 2B) fits a cumulative picture, so phrase it as "more than half of the gap is added after layer 12", not "it comes from late-layer weights".
- What looks new is the *feature-level* restoration test: restoring SAE-defined language features (or all SAE features) at one layer. No paper found does this for quantization. The closest analogues restore raw activations (2506.12044) or learn per-language weight corrections (LCD).
- An adversarial reviewer will contrast our result with LCD: language-conditional low-rank corrections recover 70-83% of the non-Latin perplexity gap. Our "language features don't carry the damage" must therefore be scoped to one layer, 64 SAE features, and activation restoration. Otherwise it appears to contradict LCD's evidence that a language-specific (even rank-1) correction carries a lot of the damage, applied at every layer.
- The gap between all SAE features (about 11%) and the full residual (about 41%) means most of the layer-12 damage that can be restored sits in the SAE reconstruction error, the "dark matter" term. That is worth stating explicitly, and it is probably the more interesting finding.
- Expected reviewer requests:
  - A random 64-feature control and a norm-matched control: 64 of 16k features may simply carry little of the residual norm, which makes 2% close to trivial.
  - Restoration at several layers.
  - Restoration that includes the SAE error term.

### Gaps
- I could not find "Marie 2025 (uneven)" or "Chimoto 2026 (calibration language)" in this pass, so I cannot confirm or deny that they localize damage mechanistically.
- I found no mixed-precision layer-sensitivity study specific to Gemma-2. I did not search for the generic layer-sensitivity literature (for example Hessian-based mixed precision) beyond the papers above.
- I found no paper that patches SAE features into a compressed model as a repair method. The closest are Faumi & Sumanathilaka (arXiv 2610.37126, Oct 2026), who use circuit-level activation and path patching on *pruned* GPT-2 as a diagnostic (for example, a 30% neuron-pruned model reaches 17.7% IOI accuracy while its perplexity of 74.6 ranks it as less damaged than random head pruning at 140.1), and Q-resafe (ICML 2025), which is a weight-level safety patch. Neither restores interpretable features to repair general loss — [arXiv 2610.37126](https://arxiv.org/pdf/2610.37126); [Q-resafe ICML 2025](https://icml.cc/virtual/2025/poster/44278)

---

## Q2. Is it known that patching interpretable features or language subspaces fails to repair compression damage? Does "feature-level repair" of quantized models exist?

### Takeaway
I found no prior study of feature-level repair, positive or negative, for quantized models. The adjacent evidence points the other way from our negative result. Raw upper-layer activation patching repairs most of the damage (2506.12044), and learned language-specific low-rank corrections repair most of the non-Latin perplexity gap (LCD). That makes our negative result *novel but in tension* with that evidence, so it needs careful scoping.

### Cited Findings
- Raw-activation patching at upper-layer MLP outputs recovers about 85-97% of the 3-bit perplexity gap (computed from Table 3) — [arXiv 2506.12044](https://arxiv.org/html/2506.12044v1)
- Language-conditional rank-2 corrections recover 70-83% of the non-Latin perplexity gap, but only 17-28% of the MMLU gap — [arXiv 2608.11786](https://arxiv.org/html/2608.11786v1)
- Steering-based repair in another domain (insecure code, arXiv 2604.16697): mean-difference steering vectors beat SAE-based ones on Llama-70B, and "steering amplifies existing representations but cannot create new ones" — [arXiv 2604.16697](https://arxiv.org/pdf/2604.16697)
- AxBench (arXiv 2501.17148): simple baselines beat SAEs for steering. This is general evidence that SAE features are a weak lever for intervention — [arXiv 2501.17148](https://arxiv.org/pdf/2501.17148)
- Duan et al.: RTN quantization and matched-perplexity magnitude pruning damage largely the same features (Jaccard 0.79-0.86, damage-score Spearman 0.98). That is a diagnostic result, not a repair — [arXiv 2606.03002](https://arxiv.org/abs/2606.03002)

### Inferences
- "SAE features are a poor handle for repairing quantization damage" fits the broader 2025-2026 evidence that SAE features underperform simple baselines for intervention (AxBench, 2604.16697). Citing those helps: it turns the result from a surprising failure into a predicted one, and that makes it more credible.

### Gaps
- No direct prior work found. Absence of evidence from about 15 searches is not proof, because 2026 workshop papers are poorly indexed.

---

## Q3. Is the importance of BOS for Gemma-2 and Gemma Scope SAEs documented? Is the Duan correction meaningful, and has Duan updated the paper?

### Takeaway
Every component is documented:
- Gemma Scope trains on non-BOS tokens and masks BOS in evaluation.
- Gemma-2's massive activations appear only with BOS.
- Gemma is known to break without BOS (lm-eval-harness, Unsloth).
- BOS outliers are a known SAE pitfall (Kissane et al.) and a known quantization pivot (IntactKV).

What nobody has documented is that Duan et al. omitted it. Their latest version (v2, 4 Jun 2026) still reports FP16 Gemma-2-2B perplexity of 458.53 (chunked) and 46.39 (sliding window), and INT7 *improving* perplexity by 5.65%. Both are strong symptoms of a broken input setup.

### Cited Findings
**Gemma Scope and BOS**
- Gemma Scope (Lieberum et al. 2024, arXiv 2408.05147) collects training activations only "from tokens which are neither BOS, EOS, nor padding". Its evaluations compute metrics "after masking out special tokens (pad, start and end of sequence)". The fetched text does not state a reason for excluding BOS — [arXiv 2408.05147](https://arxiv.org/html/2408.05147v2)
- A Gemma Scope 9B Hugging Face discussion (SAELens context) says the embedding SAEs were not trained on BOS, PAD or EOS — [HF discussion](https://huggingface.co/google/gemma-scope-9b-pt-res/discussions/4)
- Kissane et al. (2024, LessWrong/AF, "SAEs (usually) transfer between base and chat models"): outlier-norm activations, mostly BOS (almost all outliers in Qwen and Gemma v1 2B), break SAE reconstruction and are filtered out of evaluations with a norm threshold — [Alignment Forum](https://alignmentforum.org/posts/fmwk6qxrpW8d4jvbd/saes-usually-transfer-between-base-and-chat-models)

**Gemma-2's dependence on BOS**
- Owen et al., "A Refined Analysis of Massive Activations in LLMs" (arXiv 2503.22329, Mar 2025): "when the BOS token is excluded, massive activations are not observed in Gemma-7B, Gemma-2-2B, and Gemma-2-9B. However, when the BOS token is included, massive activations emerge." Also: "excluding the BOS token also leads to worsened performance across all Gemma models". The paper notes that the original massive-activations work analyzed inputs *without* BOS by default — [arXiv 2503.22329](https://arxiv.org/pdf/2503.22329)
- In lm-evaluation-harness issue #1854, Gemma scores drop sharply without BOS, and the harness default was changed (PR #1857) so that BOS is added for Gemma — [GitHub issue](https://github.com/EleutherAI/lm-evaluation-harness/issues/1854)
- Unsloth's "Fixing all Gemma bugs" writeup says BOS is critical for Gemma and that training without it gives much worse loss — [Unsloth blog](https://unsloth.ai/blog/gemma-bugs)
- A LessWrong post ("The curious case of the bos_token", June 2025) finds that Gemma-2-2B's BOS massive activation builds up gradually across layers, with dimension 334 scaled by about 6× per layer, and that BOS often takes over 50% of downstream attention — [LessWrong](https://www.lesswrong.com/posts/tr3DrQiuyxkDpPqx2/the-curious-case-of-the-bos-token)
- [prior knowledge] Attention sinks (Xiao et al., StreamingLLM, ICLR 2024, arXiv 2309.17453): initial tokens act as attention sinks, and removing them collapses perplexity — [arXiv 2309.17453](https://arxiv.org/abs/2309.17453)
- IntactKV: BOS and pivot-token outliers are the attention sinks whose quantization error matters most — [arXiv 2403.01241](https://arxiv.org/html/2403.01241v2)

**Duan et al. 2606.03002, current state**
- Versions: v1 (2 Jun 2026, titled "How Quantization Changes Interpretable Features: A Sparse Autoencoder Analysis of Language Models") and v2 (4 Jun 2026, retitled "Perplexity Can Miss SAE Feature Damage Under Quantization"). There is no v3 as of 7 Dec 2026. Single author: Evan Duan — [arXiv abs](https://arxiv.org/abs/2606.03002); [v1 HTML](https://arxiv.org/html/2606.03002v1)
- v2 setup, from the PDF text and HTML:
  - Gemma Scope layer-12 residual SAE, width 16,384, on Gemma-2-2B; WikiText-2-raw, "non-empty lines are concatenated and tokenized before evaluation".
  - Non-overlapping 256-token blocks for Gemma; sliding window 2048 with stride 512.
  - Simulated per-output-channel RTN weight quantization, not GPTQ.
  - Survival is defined as Pearson c > 0.9.
  - The text never mentions BOS, `prepend_bos` or special tokens.
  - [arXiv 2606.03002v2](https://arxiv.org/html/2606.03002v2)
- v2 numbers:
  - Table 3: FP16 chunked perplexity 458.53 and sliding 46.39.
  - Chunked perplexity: RTN INT8 470.56 (+2.62%), INT7 432.64 (−5.65%), INT6 476.82 (+3.99%).
  - Sliding perplexity: INT7 43.38 (−6.49%), INT6 44.79 (−3.45%).
  - Gemma survival: INT8 99.1%, INT7 81.3%, INT6 51.3%, INT4 12.4%.
  - Appendix D ran the sliding-window check specifically "to check whether the high absolute Gemma perplexity under the chunked … protocol was caused by context resets". The author noticed the anomaly and attributed it to context length, not BOS.
  - [arXiv 2606.03002v2](https://arxiv.org/html/2606.03002v2)

### Inferences
- **Not trivial, but the contribution is "showing a published headline is an artifact", not "discovering BOS matters".** Every reviewer-facing ingredient is known, so "BOS matters for Gemma" by itself is a bug report. The meaningful part is the consequence: Duan's central evidence for "perplexity misses feature damage" is Gemma INT6 at 51.3% survival with perplexity improving. That evidence appears to come largely from running the model off-distribution, since we measure about 98% survival with BOS. Overturning a paper's headline with a documented mechanism is a legitimate short contribution or reproducibility note, especially since the author saw the anomaly (Appendix D) and misdiagnosed it.
- **Strengthen it:**
  1. Use Duan's exact RTN per-channel protocol, WikiText-2 and 256-token chunks, changing only BOS. If our 51% → 98% used GPTQ or a different setup, a reviewer can call it apples to oranges.
  2. Report Duan's own red flags (FP perplexity 458 and 46 against about 16 with BOS; quantization *improving* perplexity).
  3. Frame it as a general pitfall: SAEs trained without BOS still need BOS in the forward pass, because the model's computation, including the massive-activation and sink machinery, depends on it. Cite Owen et al. 2503.22329, Gemma Scope's masking, Kissane et al. and IntactKV as the mechanism.
  4. Check whether Duan's Pythia-70M results (62.4% at INT6) are also affected. Pythia has no BOS dependence of this kind, so that part of the conclusion may stand, and saying so is fair.
- Etiquette and risk: contact the author before submission. A v3 could make the critique moot or turn it into a "confirmed by the authors" note. Present it as a protocol correction, not an accusation.

### Gaps
- I did not fetch the SAELens docs to confirm the `prepend_bos` default (I believe Gemma Scope configs in SAELens set `prepend_bos=True`, but this is unverified).
- SAEBench's BOS handling was not checked.
- I found no source that quantifies Gemma-2-2B WikiText perplexity with and without BOS, beyond Owen et al.'s qualitative "worsened performance" (their Tables 1 and 6 hold numbers I did not extract).
- I did not search for any public comment, OpenReview review or erratum on Duan et al. Only the arXiv version history was checked.
