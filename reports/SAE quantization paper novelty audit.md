# Lead with GPTQ causality, not survival

Of the eight claims, only one is clearly new and central: **the causal effect of language-selective SAE features survives GPTQ at 6 bits and grows (about 1.22x) at 4 bits.** No 2023–2026 paper found runs SAE feature ablation, or any language-feature intervention, on a GPTQ- or AWQ-quantized model. The closest neighbour, Duan et al. (arXiv 2606.03002), uses the same model, SAE and layer but is observational, uses RTN, and names causal validation as "the next step" ([arXiv 2606.03002](https://arxiv.org/html/2606.03002v1)). Two other claims are novel but narrower. The first is the feature-level restoration result (about 2% / 11% / 41%); no prior work restores SAE features into a quantized model, though raw-activation patching is established. The second is the BOS correction; every ingredient is documented, but nobody has pointed out that Duan omits BOS. The rest is either established or partly known. The 27/27 group ablation replicates Deng et al. on the same Gemma-2/Gemma Scope setup. The Belebele null and output-language switching are known effects at full precision. The survival-versus-function contrast was already shown for pruning, with the survival numbers being Duan's. Identity retrieval is new but probably trivial unless its nulls fail. The same-yardstick read/write analysis is a useful calibration of Duan's metric, but at GPTQ INT4 it shows read and write drifting by **comparable amounts (27 vs 29 noise-floor units)**. That rules out "quantization breaks how features are read, not what they write" as the 4-bit headline. The 4-page EACL short paper should therefore make three contributions: causal persistence and amplification under GPTQ (main), restoration localization (second), and the BOS correction (third). The read/write analysis, retrieval, Belebele and 9B go to appendices. Spend most of the roughly 7 GPU-days on hardening the amplification statistic and the restoration controls.

## Claim-by-claim verdicts at a glance

| # | Claim | Literature status | Verdict |
|---|---|---|---|
| 1 | 64-feature group ablation causal in 27/27, matched controls, dose-response, 9B | Partially known (direction established on the same model and SAE) | Keep as replication-precondition, with citations |
| 2 | Effect preserved at 6-bit, amplified 1.22x at 4-bit GPTQ | Novel; no prior SAE intervention under GPTQ/AWQ | **Keep as main contribution**, after hardening |
| 3 | About zero Belebele effect | Partially known (PPL-vs-task dissociation reported) | Reframe: one sentence plus appendix |
| 4 | Planned output-language test | Established at full precision on Gemma-2 + Gemma Scope | Reframe as a mechanism check; novel only crossed with bit-width |
| 5 | Restoration: language features ~2%, all SAE ~11%, residual ~41% | Partially known (activation patching repairs quantization); feature-level version new | Keep as contribution, re-scoped, with controls |
| 6 | Survival vs function; read 27 vs write 29 floor units | Survival numbers are Duan's; dissociation shown for pruning; same-unit measurement new | Reframe; cut the "reads break, writes persist" headline |
| 7 | Fingerprint identity retrieval ~100% | New in this setting but likely trivial | Cut from the main text; appendix only, with nulls |
| 8 | BOS correction to Duan (458 → 16; 51% → 98%) | Background established; correction new | Keep as a short third contribution |

## The causal core: one new result sitting on replicated foundations

### Claim 1 is a precondition, not a finding

That ablating language-specific features raises loss mainly on the target language is **already published on Gemma-2-2B/9B with Gemma Scope**. Deng et al. (ACL 2025) ablate the top-2 features per language across 10 languages. Target-language CE rises far more than CE on other languages, and joint ablation of two French features sometimes exceeds the sum of single ablations ([arXiv 2505.05111](https://arxiv.org/html/2505.05111v1); [ACL Anthology](https://aclanthology.org/2025.acl-long.229)). Andrylie et al. (SAE-LAPE) show the same for 15 languages, including Gemma 2 2B/9B with Gemma Scope, with a dose-response in steering magnitude α rather than group size ([arXiv 2507.11230](https://arxiv.org/pdf/2507.11230)). LangFIR repeats it on Gemma 3 with Gemma Scope 2 ([arXiv 2604.03532](https://arxiv.org/html/2604.03532v1)). The neuron-level origin is Tang et al. ([ACL 2024](https://aclanthology.org/2024.acl-long.309)). The killer detail for wording is that arXiv 2604.05090 (ACL 2026) **already uses matched random control sets on Gemma-2-2B with Gemma Scope**: English 1.50 vs 0.96 PPL ratio, Hindi 2.79 vs 1.06 ([arXiv 2604.05090](https://arxiv.org/html/2604.05090v1)). So "first matched-control test" is unavailable. What remains genuinely ours is breadth and rigor: **27 languages instead of 10–15, 64-feature groups, sign consistency in 27/27, and a group-size dose-response.** Deng's synergy result should be cited next to our group framing. The 9B replication is not new by itself, because Deng and Andrylie both cover 9B.

Wording risks: avoid "we show language features are causal" as a contribution, "first" anything, and "with controls, unlike prior work". Write instead "replicating Deng et al. and Andrylie et al. at 27 languages with matched non-selective controls (cf. 2604.05090)". **No new experiment is needed.** Report per-language bootstrap CIs if they are not already in the draft.

### Claim 2 is the paper, and it is exposed on two flanks

No paper found tests SAE ablation, activation patching or language steering in GPTQ/AWQ models. Duan stays observational and RTN-only ([arXiv 2606.03002](https://arxiv.org/html/2606.03002v1)). The audit found no scoop. Two neighbours, though, set the burden of proof. Bhandari & Wade's "Steering Under Compression" studies CAA steering vectors on Gemma-2-9B-it and three other models under INT8 and NF4. GPTQ and AWQ are excluded by design. Steering is largely preserved: NF4 vectors keep cosine 0.945–0.990 with FP16. And **an earlier 1.1–1.2x coefficient inflation under quantization did not replicate (ratios 0.74–1.12x)** ([arXiv 2609.06473](https://arxiv.org/html/2609.06473)). Our 1.22x sits exactly in the range that failed to replicate for them. The same paper shows how a baseline shift (Mistral GSM8K 0.545 → 0.365 at NF4) can masquerade as a change in intervention effect. The second flank is mechanism. The intuition that "quantized models have less redundancy" is not cleanly supported: Singh & Sajjad find that quantization changes neuron redundancy differently in Phi-2 and Llama-2 ([AACL-IJCNLP 2025](https://aclanthology.org/2025.ijcnlp-long.123.pdf)). Language-unequal quantization damage is well documented, for example GPTQ INT3 perplexity ratios of 1.35x for English vs 4.37x for Arabic ([arXiv 2608.11786](https://arxiv.org/html/2608.11786v1)). That makes "the remaining signal leans harder on selective features" a plausible hypothesis, but only a hypothesis.

Wording risks: "amplified" needs a CI that excludes 1. Do not explain it with "fragility", "lost redundancy" or "compensation" as fact; present these as hypotheses. Scope the 4-bit claim to Gemma-2-2B unless quantized 9B was actually run. A 9B model in bf16 fake-quant (about 18 GB) will not fit on an 11 GB 2080 Ti. Cite Duan as "the work we extend: they ask whether features survive; we ask whether their causal role does". **Minimal experiment (about 1.5 GPU-days):**

- Recompute the ratio as relative or log excess over the higher 4-bit baseline loss, so a baseline shift cannot produce it.
- Bootstrap over sequences and languages.
- Run 2 extra GPTQ calibration seeds.
- Add a Gaussian weight-noise model matched to GPTQ-INT4 L2 error, to test whether any perturbation of that size amplifies the effect. If noise also amplifies, write "4-bit perturbation"; if not, "GPTQ-specific".

### Claims 3 and 4 confirm known behaviour unless crossed with bit-width

Andrylie et al. already report that language features "influence PPL" but "do not reliably impact downstream task performance" on XWinograd. Suppressing only middle layers, the analogue of our single-layer 64-feature ablation, gives "negligible performance changes" ([arXiv 2507.11230](https://arxiv.org/pdf/2507.11230)). Mondal et al. find that manipulating language neurons gives no XNLI/XQuAD gains and that random neurons do as well ([arXiv 2503.17456](https://arxiv.org/html/2503.17456v1)). The Belebele null is therefore expected. Tang et al. report comprehension degradation, so cite the disagreement ([arXiv 2402.16438](https://arxiv.org/abs/2402.16438v1)). **Verdict: one sentence in the main text** ("consistent with Andrylie et al. and Mondal et al., ablation does not move Belebele"), with the table in the appendix. Do not claim "language features are not needed for comprehension". Do not report legacy-RTN INT4 Belebele, which earlier analysis found at 23.6%, below chance. It would only become new if ablation hurt Belebele at 4 bits but not at full precision; that is not worth GPU time now.

Output-language switching is **established on our exact model and SAE family**:

- Chou et al. shift output language with a single Gemma Scope feature on Gemma-2-2B/9B, with up to 90% FastText success ([arXiv 2507.13410](https://arxiv.org/html/2507.13410v2)).
- Deng et al. report 95.8–96.2% Spanish continuation success on Gemma 2 ([arXiv 2505.05111](https://arxiv.org/html/2505.05111v1)).
- 2604.05090 shows that ablating Hindi feature sets makes Gemma-2-2B collapse into fluent English, which **lowers** perplexity (ratio 0.31) and so confounds loss-based metrics ([arXiv 2604.05090](https://arxiv.org/html/2604.05090v1)).

The test's real value is as a mechanism check on claims 1–2. Is the loss increase a switch to another language or degradation within the language? Does the 4-bit amplification come from more switching? **"Switch rate under pure ablation, as a function of GPTQ bit-width" appears nowhere in the literature.** That is the only framing worth the roughly 1 GPU-day: 6–9 languages, FP/6/4-bit, K64 vs matched controls, 32–48 greedy tokens, fastText or GlotLID. The notes did not verify whether Deng or Chou report switching under pure ablation as opposed to additive steering.

## Restoration localizes damage, but the interesting number is 11 versus 41

Prior work already establishes the coarse picture. Weight-only 3–4-bit damage builds up in activations across layers and shows up late. In "Why Do Some Inputs Break Low-Bit LLM Quantization?", patching full-precision upper-layer MLP down-projection outputs recovers roughly **85–97% of the 3-bit perplexity gap**. For example, Mistral-12B AWQ3 goes from 8.67 to 6.05 against an FP 5.60. Restoring late-layer *weights* to 16-bit barely helps (8.67 → 8.05) ([arXiv 2506.12044](https://arxiv.org/html/2506.12044v1)). QEP identifies accumulated cross-layer error as the main bottleneck of GPTQ-style PTQ ([arXiv 2504.09629](https://arxiv.org/html/2504.09629v1)). What nobody has done is restore **SAE-defined features**, language-specific or not, into a quantized model and measure the share of the gap recovered. That part is new.

The adversarial reading is strong, and the paper must pre-empt it. Language-Conditional Dequantization recovers **70–83% of the non-Latin perplexity gap with per-language rank-2 corrections**. For Arabic and Japanese the useful subspace is "effectively one-dimensional" ([arXiv 2608.11786](https://arxiv.org/html/2608.11786v1)). Language-specific directions therefore *can* carry much of the damage, but only when corrections are learned and applied at every layer. "Language features don't carry the damage" must be scoped to one layer, 64 SAE features and activation restoration. Second, 64 of 16,384 features may simply hold little residual norm, which would make 2% nearly trivial. Third, the gap between all SAE features (about 11%) and the full residual (about 41%) means **most restorable layer-12 damage lives in the SAE reconstruction error**. That is arguably the more interesting finding. It fits 2025–2026 evidence that SAE features are a weak handle for intervention: AxBench finds simple baselines beat SAEs for steering ([arXiv 2501.17148](https://arxiv.org/pdf/2501.17148)), and 2604.16697 finds mean-difference vectors beat SAE-based ones ([arXiv 2604.16697](https://arxiv.org/pdf/2604.16697)). Citing these makes the negative result predicted rather than odd. Restoring the full residual at mid-depth layer 12 recovers only 41%, which fits the cumulative picture. Phrase it as "more than half of the gap is added after layer 12", **not** "damage comes from late-layer weights".

**Verdict: keep as the second contribution.** Wording risks: avoid "language features do not carry quantization damage" without "at layer 12, under activation restoration". Avoid "SAE features cannot repair quantization" in general. Use one set of numbers: the earlier lit review quotes 2.6% / 39.3%, the brief says ~2% / ~41%, so make sure the draft macros match the GPTQ run. **Minimal experiment (about 1 GPU-day):**

- A random-64 restoration.
- A norm-matched-64 restoration.
- "All SAE features + error term" (which should equal the residual, as a sanity check).
- If time allows, residual restoration at about layers 6 and 18, to draw the cumulative curve.

## Same-yardstick drift is useful, but its 4-bit answer kills the original headline

The activation-survival test and its grim INT4 numbers belong to Duan. With the same Gemma Scope layer-12 16k SAE on Gemma-2-2B, they report 12.4% survival at RTN INT4 and 51.3% at INT6, with Pearson c > 0.9 as the survival criterion ([arXiv 2606.03002v2](https://arxiv.org/html/2606.03002v2)). Borobia et al. already showed for pruning that **geometric survival does not track causal importance**: robust and fragile features differ by at most 1.2% in ablation KL ([arXiv 2603.25325](https://arxiv.org/html/2603.25325v1)). Several results lower the surprise that features "stay causally used" under quantization:

- Steering vectors survive NF4 nearly collinear ([arXiv 2609.06473](https://arxiv.org/abs/2609.06473)).
- Elluru et al. find that quantization leaves "surviving features better aligned" than pruning ([arXiv 2603.25035](https://arxiv.org/abs/2603.25035)).
- Gupte et al. show frozen SAEs transfer to pruned Gemma-2-2B at the dictionary level ([arXiv 2507.15977](https://arxiv.org/html/2507.15977v1)).

The read/write distinction itself is established. Arad et al. separate input and output features and find that high scores on both rarely co-occur ([arXiv 2505.20063](https://arxiv.org/abs/2505.20063)). Che & Li show that installation and removal measures "diverge sharply" ([arXiv 2610.07270](https://arxiv.org/abs/2610.07270)). Makelov et al. show that patching effects and representation can come apart ([arXiv 2311.17030](https://arxiv.org/abs/2311.17030)).

**Is the same-yardstick analysis useful? Yes, but as a calibration, not as a headline.** No prior work measures encoder-side and decoder-side drift of the *same* SAE features under one weight perturbation, in units of a numerical-noise floor. Duan reports no noise floor for Gemma or bf16; its only null is FP16-vs-FP16 on Pythia ([arXiv 2606.03002v2](https://arxiv.org/html/2606.03002v2)). The analysis is the right answer to the "13% survival vs 99.7% identity compares different yardsticks" critique. What it shows, though, is not what the original title promised. The repo's own table ([`out/srw/symmetric_table.csv`](../out/srw/symmetric_table.csv), produced by [`scripts/g0/srw/symmetric.py`](../scripts/g0/srw/symmetric.py)) shows two things:

- **At 6 bits, reads drift more than writes** in floor units: GPTQ 5.0 vs 2.9, matched RTN 7.1 vs 4.1.
- **At 4 bits, writes drift as much or more**: GPTQ 27.0 vs 29.2, matched RTN 40.9 vs 47.5, legacy RTN 53.7 vs 61.2.

The table's other column tells a different story. It gives the share of features that fall within the floor's 5th percentile. At GPTQ INT4 that is 1.9% on the read side vs 11.7% on the write side, and at INT6 28.9% vs 92.4%. The median says "comparable" while the tail share says "writes better preserved". Reviewers will notice that the two summaries disagree. The units are also only partly commensurable. One side is a per-token correlation over sparse activations, which is sensitive to low-peak features, as Duan shows. The other is a cosine of averaged logit effects, which averages noise out. Lee & Heimersheim warn that direction-dependent sensitivity and activation anisotropy confound such comparisons ([arXiv 2410.12555](https://arxiv.org/html/2410.12555v1)).

**Verdict: reframe.** The defensible sentence is: "Duan's R > 0.9 threshold is strict. On a noise-calibrated scale, read and write sides drift by similar amounts at 4 bits, and reads drift more at 6 bits. The 'surviving' label depends on the criterion, not on a read/write asymmetry." The appendix should report full per-feature distributions and floor variance. Must-cite: Duan, Borobia, Arad, Che & Li, Makelov, Lee & Heimersheim. Overclaims to avoid: "activations die but function survives", "quantization changes how features are read more than what they write" (false at INT4), "first read/write dissociation", and any reuse of "13% vs 99.7%". **Minimal experiment: none on GPU.** Run the R-threshold sweep (0.5–0.99) and quantile summaries on CPU.

## Identity retrieval probably measures the network, not the feature

No compression study uses per-feature effect fingerprints for identity retrieval, so the claim is new, but it is likely to be trivially true. The ablation removes the same frozen decoder direction in both models, and cosine is scale-invariant. Each fingerprint is therefore roughly the downstream Jacobian applied to a fixed direction. Retrieval among 1,487 near-orthogonal directions in a 2,304-dimensional residual stream succeeds whenever the Jacobian perturbation is smaller than the gap between fingerprints. **That holds for any set of distinct directions.** This is a linear-algebra inference, not an observed number; the notes found no paper that reports a random-direction retrieval baseline. Supporting evidence: steering vectors stay nearly collinear under NF4 ([arXiv 2609.06473](https://arxiv.org/abs/2609.06473)). Covariance-matched random directions have real downstream effects ([arXiv 2410.12555](https://arxiv.org/html/2410.12555v1)). Random baselines can match trained SAEs on some metrics ([arXiv 2602.14111](https://arxiv.org/html/2602.14111)). The repo's own swap-direction control already found real-direction error only about 1.14–1.18x the swapped error, i.e. mostly generic drift.

Of the planned nulls, only two are informative:

- **kNN-restricted retrieval** among each feature's ~10 nearest decoder neighbours, including feature-split and absorption siblings.
- **Read-side retrieval**, which matches activation profiles to the 1,487 full-precision profiles. If it also reaches ~100%, the original "activation fails, identity survives" contrast was an artifact of using a strict threshold on one side and a lenient argmax on the other.

Covariance-matched random directions and GPTQ-L2-matched Gaussian noise will probably also hit ~100%. They are still worth running, because they are cheap and they settle the question. A bit-width sweep down to 3 or 2 bits would locate where identity breaks, and a 100% figure means something only relative to that breaking point. **Verdict: cut from the main text; appendix only, with the nulls reported.** Never state "features keep their identity". At most write "fingerprints remain nearest-neighbour separable, as do [random directions]". If the saved fingerprints exist, this is mostly CPU work, about 0.5 GPU-day otherwise.

## The BOS correction overturns a headline with documented mechanics

Every component is established:

- Gemma Scope collects training activations only from tokens "neither BOS, EOS, nor padding" and masks them in evaluation ([arXiv 2408.05147](https://arxiv.org/html/2408.05147v2)).
- Owen et al. find that "when the BOS token is excluded, massive activations are not observed in … Gemma-2-2B, and Gemma-2-9B", and that excluding BOS worsens performance across Gemma models ([arXiv 2503.22329](https://arxiv.org/pdf/2503.22329)).
- lm-evaluation-harness changed its default to add BOS for Gemma after scores collapsed without it ([GitHub #1854](https://github.com/EleutherAI/lm-evaluation-harness/issues/1854)), and Unsloth documents the same dependence ([Unsloth](https://unsloth.ai/blog/gemma-bugs)).
- BOS outliers are a known pitfall for frozen-SAE transfer ([Kissane et al.](https://alignmentforum.org/posts/fmwk6qxrpW8d4jvbd/saes-usually-transfer-between-base-and-chat-models)) and a known quantization pivot ([IntactKV](https://arxiv.org/html/2403.01241v2)).

What is new is the consequence. Duan's v2 (4 Jun 2026, retitled "Perplexity Can Miss SAE Feature Damage Under Quantization"; no v3 as of 7 Dec) still reports **FP16 Gemma-2-2B perplexity of 458.53 chunked and 46.39 sliding-window**. It also has INT7 *improving* perplexity by 5.65%, and the text never mentions BOS. Its Appendix D tested context resets as the cause and so misdiagnosed the anomaly ([arXiv 2606.03002v2](https://arxiv.org/html/2606.03002v2)). Duan's central evidence for "perplexity misses feature damage" is 51.3% survival at INT6 alongside flat or improving perplexity. If that becomes ~98% once BOS is restored, the evidence rests largely on an off-distribution input.

**Verdict: keep as a short third contribution** (one paragraph plus appendix). Wording risks: say "protocol correction", not "Duan is wrong". Do not claim "we discover that BOS matters". Say instead "a known Gemma-2 requirement (Owen et al.; Gemma Scope) was not met". Keep the Pythia half of Duan's result separate, since Pythia lacks this BOS dependence and its 62.4% at INT6 may stand. **Minimal experiment (about 0.25 GPU-day):** rerun Duan's *exact* protocol (per-channel RTN, WikiText-2, 256-token chunks) changing only BOS. If the 51% → 98% figure came from GPTQ or another setup, a reviewer can call it apples to oranges. Contact the author before submission; a v3 could turn this into a footnote.

## Recommended paper and GPU plan

**Headline:** *"Language features stay causal under 4-bit GPTQ, but do not hold its damage."* Alternative: *"Quantized Gemma-2 leans harder on its language features."* Use the latter only if the amplification CI holds after baseline normalization and the noise control.

**Revised contribution list for the 4-page EACL SRW short:**

- **C1 (main).** The first causal test of SAE features under GPTQ. Ablating a language's 64 most selective Gemma Scope features keeps its target-specific harm at 6 bits and increases it at 4 bits [ratio, CI, baseline-normalized]. This holds across 27 languages, over preconditions that replicate Deng et al. and Andrylie et al. (27/27, matched controls, dose-response, 9B at full precision).
- **C2.** At layer 12, restoring the language features recovers about 2% of the 4-bit gap [vs random-64 X%], all SAE features about 11%, and the full residual about 41%. Most restorable damage therefore sits outside the SAE dictionary and accumulates after layer 12.
- **C3.** Omitting BOS, which Gemma Scope excludes in training and Gemma-2 needs, inflates FP perplexity from about 16 to 458 and deflates INT6 survival from about 98% to 51% in prior work.
- **Appendix.** Noise-floor-calibrated read/write drift (comparable at 4 bits); identity retrieval with nulls; Belebele null; output-language switch rates if run; tiers; 9B.

**Prioritized experiments** (about 7 GPU-days on one RTX 2080 Ti, Gemma-2-2B only):

| Priority | Experiment | Serves | Est. GPU |
|---|---|---|---|
| 1 | Amplification hardening: log/relative excess, bootstrap CIs, 2 extra GPTQ calibration seeds | C1 | 1.0 d |
| 2 | Matched-L2 Gaussian weight-noise model: ablation excess (+ write cosine, retrieval in the same pass) | C1, appendix | 0.75 d |
| 3 | Restoration controls: random-64, norm-matched-64, SAE+error; residual restoration at ~L6/L18 | C2 | 1.0 d |
| 4 | Duan's exact RTN protocol ± BOS (and Pythia check) | C3 | 0.25 d |
| 5 | Output-language switch rate under ablation × {FP, 6, 4-bit}, 6–9 languages, GlotLID/fastText | C1 mechanism | 1.0 d |
| 6 | Identity nulls: kNN-restricted and read-side retrieval, cov-matched random directions, 3-bit sweep | appendix | 0.5 d (CPU if fingerprints saved) |
| — | Buffer for reruns | — | ~2 d |

**Drop for EACL:**

- Quantized-9B runs (they do not fit in 11 GB at bf16 fake-quant).
- AWQ (AutoAWQ is archived).
- GGUF/NF4 and Gemma-3 replications; defer these to NAACL.
- Belebele extensions.
- Multilingual-calibration ablations. They are relevant to reviewers but are a different paper.

## Sources that need manual checks

Several items the brief names could not be confirmed in this audit. The earlier lit-review pass reported finding some of them; where the two passes disagree, treat the item as unverified until someone opens it.

**Not found or not retrievable this pass:**

- **Neurocomputing PII S0925231226022241** returned 403. A snippet suggests pruning SAE diagnostics plus exploratory INT8/INT4 quantization probes. This is the largest scoop risk; check whether the probes are causal.
- **"Faumi et al. 2026 GPT-2 pruning crosscoders"** matched nothing. The distinct Faumi & Sumanathilaka papers ([2610.37126](https://arxiv.org/pdf/2610.37126)) concern pruning and distillation diagnostics, not repair.
- **Marie 2025 ("uneven")** and **Chimoto 2026 (calibration language)** were not found by the damage-localization search. The earlier pass listed them as arXiv 2508.20893 and 2601.18306; confirm their authors and claims before citing.
- **Kojima et al. 2024** (cited in the draft's limitations), **Gurgurov et al. 2507.22608** (PDF too large to fetch) and **Al Ghussin et al. 2026 / arXiv 2605.23036** were not verified. Any of them may contain random-neuron controls, many-language sweeps or downstream evaluations that bear on claims 1 and 3.

**Cited from memory, or with figure-only numbers:**

- Recalled from memory and not re-fetched: LLM.int8(), SmoothQuant, Bondarenko et al., Sun et al. massive activations, StreamingLLM, Paulo & Belrose (~30% shared latents), Kissane et al.'s specific numbers, Gur-Arieh et al., Makelov et al.
- Unverified details: the SAELens `prepend_bos` default; Elluru et al.'s quantization method; Deng et al.'s exact CE numbers, which appear only in figures.

## Conclusion

The audit reverses the paper's original centre of gravity. The survival-versus-identity contrast, once the headline, is the most pre-empted and least robust piece. The noise-calibrated analysis built to rescue it shows read and write drifting about equally at 4 bits. Meanwhile, the unglamorous group-ablation-under-GPTQ result is the one thing no 2023–2026 paper has done. Duan explicitly invites it, so the scoop risk is real and the window is short. Submitting in December with C1 hardened beats a stronger paper in March.

The one result that could change this plan is the matched-noise control. If generic weight noise of GPTQ-INT4 magnitude produces the same 1.2x amplification, C1 becomes a statement about perturbation size rather than quantization. The paper would still stand, but the title should then say "weight perturbation" and the restoration and BOS results should carry more of the weight.
