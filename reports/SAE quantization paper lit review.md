# Reframe the paper before adding experiments

As written, the paper would probably be rejected. The data are not the problem. The problems are the manuscript and the headline claim. `main.tex` reads as a course audit log: four RQs, internal test codes (F5, H-G4, "Study G", "frozen predictions"), heavy hedging, and an abstract with about ten numbers. Its headline contrast, "13% activation survival vs 99.7% identity", compares a read-side metric with a write-side metric that is close to guaranteed by construction. My estimate is about 25–35% acceptance as-is at either the EACL or the NAACL SRW. With a reframing and 2–3 cheap controls, I put it at roughly 55–65%. These are my judgments, set against historical base rates of about 55% (EACL 2024 SRW) and about 60% (NAACL 2024/2025 SRW) ([EACL 2024 SRW front matter](https://preview.aclanthology.org/fix_video/2024.eacl-srw.0.pdf); [NAACL 2025 SRW front matter](https://aclanthology.org/2025.naacl-srw.0.pdf)). On the literature, the exact niche is still open: language-selective SAE features under weight quantization, tested causally across 27 languages. But the general claims the paper leans on are now crowded: "perplexity misses feature damage", "activation survival ≠ causal importance", and "frozen SAEs transfer to compressed models". Two possible scoops are unverified and must be checked by hand. **Recommendation: submit a reframed 4-page short paper to EACL SRW on 15 Dec.** If it is rejected on 5 Jan, use the reviews to build an 8-page version for NAACL SRW on 11 Jan. Submit the paper anonymized. The current PDF names the authors and links the GitHub, HF and W&B pages, so in its present state it would be desk-rejected.

## The headline is the weakest part of a strong dataset

The evidence that holds up is substantial. Ablating 64 selective features gives positive excess harm over matched controls in **27/27 languages** on Gemma-2-2B and on 9B, with dose–response in every language. The features still matter causally at INT4 even though most fail the activation cutoff: the median effect ratio is 1.54 for legacy RTN and 1.22 for GPTQ. Restoring FP activations repairs only **2.6%** of the INT4 loss gap, against 39.3% for the full residual. Survival differences between resource tiers mostly disappear once you adjust for activation strength. And the BOS reproduction finding (FP perplexity 458.4 → 16.1) is real and well grounded.

The problem is how these results are packaged. The "99.7% identity" figure comes from `scripts/g0/phase1_func_f5_metrics.py`. For each feature, it checks whether that feature's own FP output-effect fingerprint is the top-1 match among the 1,487 sampled features. The ablation removes the **same fixed SAE decoder direction** in the FP and quantized models, and cosine is scale-invariant. So the test mostly asks whether later layers map a fixed direction similarly, which is almost guaranteed when 1,487 near-orthogonal directions pass through a mildly perturbed network. The methods notes make the same point independently: nearest-neighbour identity among a fixed dictionary is preserved "even by generic drift", and no published threshold exists for this test ([methods notes, citing Paulo & Belrose for the seed-to-seed noise floor](https://arxiv.org/html/2501.16615)). The paper's own swap-direction control already concedes that the INT4 drift is **mostly generic**, with real-direction error only about 1.14–1.18× the swapped-control error.

A more defensible headline is this: **quantization disrupts how language features are read (encoder activations) far more than what they write (decoder effects), so activation-survival audits overstate functional damage.** The support should come from (i) the group-level causal results, which are not trivial by construction, and (ii) a hardened write-side test, not raw top-1 retrieval.

A second weakness is that the main figures use "legacy RTN", the Duan-reproduction quantizer that shares attention scales across heads. At INT4 it drives Belebele accuracy to **23.6%, below the 25% chance level**. The headline therefore sits on a broken model and a non-standard quantizer. Promote matched RTN and GPTQ to the main text and move legacy RTN to an appendix as "Duan's setting".

## The niche is open, but the surrounding claims are taken

**Duan (arXiv 2606.03002, submitted to TMLR)** is the paper reviewers will compare you against. It uses Gemma-2-2B with a frozen SAE, RTN at INT8–INT4 and Pearson survival with R>0.9, and finds peak activation is the strongest predictor of survival (AUC 0.92–0.97) ([arXiv 2606.03002](https://arxiv.org/abs/2606.03002)). The methods notes report that it also uses the Gemma Scope layer-12 16k canonical SAE, but another note could not confirm this, so check it ([html v2](https://arxiv.org/html/2606.03002v2)). Your "activation strength, not selectivity or tier, predicts survival" result is therefore a multilingual special case of Duan's finding. Present it as confirmation, not as a discovery. Duan lists as its own limitations "simulated RTN", a single layer, and no causal interventions or downstream tasks. Your causal ablation and restoration results directly fill that gap, so lead with them.

**Borobia et al. (arXiv 2603.25325)** already state for pruning that "geometric feature survival does not predict causal importance" ([arXiv 2603.25325](https://arxiv.org/abs/2603.25325)). Do not claim to be first to report a dissociation. Spell out the difference: theirs is survival vs importance under pruning, yours is read-side vs write-side under quantization, with restoration. Elluru et al. find that quantized VLM features "stay better aligned" than pruned ones, which is consistent with your write-side stability ([arXiv 2603.25035](https://arxiv.org/abs/2603.25035)). The "metrics miss mechanistic damage" framing is now crowded: Faumi & Sumanathilaka ([2610.37126](https://arxiv.org/abs/2610.37126)), Sathyanarayanan & Xu ([2609.23125](https://arxiv.org/abs/2609.23125)) and Singh et al. ([2610.04403](https://arxiv.org/abs/2610.04403)) all make it in late 2026. It should not carry your novelty.

On the multilingual side, the closest work is **Chou et al.**, who steer output language with Gemma Scope features on Gemma-2-2B/9B and score it with fastText LID plus LaBSE, without quantization ([arXiv 2507.13410](https://arxiv.org/abs/2507.13410)). **Al Ghussin et al.** argue that English-trained SAEs give unreliable language control, which is a direct objection to Gemma Scope ([arXiv 2605.23036](https://arxiv.org/abs/2605.23036)). **Gurgurov et al.** find that non-Latin scripts have more specialized language neurons, which supports your result that feature counts follow script and distinctiveness rather than resources ([ACL Anthology](https://aclanthology.org/2025.ijcnlp-long.156)). On the quantization side, Marie & Fujita report that low-resource languages degrade more under 4/2-bit PTQ across 55 languages ([arXiv 2508.20893](https://arxiv.org/abs/2508.20893)). Chimoto et al. (EACL 2026) attribute multilingual quantization failures to cross-language differences in activation range, the nearest internal-mechanism link to your activation-strength account ([arXiv 2601.18306](https://arxiv.org/abs/2601.18306)). Your BOS critique is well supported: Gemma Scope SAEs were trained excluding BOS ([Gemma Scope report](https://arxiv.org/html/2408.05147v2)), Gemma-2 massive activations appear only with BOS ([arXiv 2503.22329](https://arxiv.org/pdf/2503.22329)), and frozen-SAE transfer is known to fail on outlier-norm BOS activations ([Kissane et al., LessWrong](https://www.lesswrong.com/posts/fmwk6qxrpW8d4jvbd/saes-usually-transfer-between-base-and-chat-models)). Citing these makes the BOS point "a known Gemma-2 requirement was violated" rather than a gotcha.

### Must-cite list

The list below adds to what `references.bib` already has (Duan, Borobia, Hoang, Chang, Vaidyanathan, Deng, Marchisio 2024, Gemma Scope).

| Work | Why it is needed | Status |
|---|---|---|
| Gupte, Chhabra, Khalili 2025, [2507.15977](https://arxiv.org/abs/2507.15977) | Origin of "frozen FP SAE on a compressed model" | Verified abstract; methods unverified |
| Gupte, Zhang, Khalili 2026, [2608.25941](https://arxiv.org/abs/2608.25941) | Activation-aware perturbation energy; explains GPTQ > RTN | Verified |
| Chou et al. 2025, [2507.13410](https://arxiv.org/abs/2507.13410) | Same model and SAE; LID-based behavioral standard | Verified |
| Al Ghussin et al. 2026, [2605.23036](https://arxiv.org/abs/2605.23036) | English-trained SAE objection | Verified |
| Andrylie et al. 2025, [2507.11230](https://arxiv.org/abs/2507.11230); Gurgurov et al. 2025, [2507.22608](https://arxiv.org/abs/2507.22608v3) | SAE and neuron language features; script effect | Verified |
| Marie & Fujita 2025, [2508.20893](https://arxiv.org/abs/2508.20893); Chimoto et al. 2026, [2601.18306](https://arxiv.org/abs/2601.18306) | Multilingual quantization harm; activation-range mechanism | Verified |
| Language-specific calibration for pruning, [2408.14398](https://www.arxiv.org/pdf/2408.14398) | Low-activation language neurons are pruned first | Verified (search) |
| 2503.22329 (massive activations need BOS); Kissane et al. 2024 | BOS critique | Snippet only; verify authors |
| Delisle & Tan 2026, [2611.13548](https://arxiv.org/abs/2611.13548) | Massive activations confound SAE metrics | Verified |
| Paulo & Belrose, [2501.16615](https://arxiv.org/html/2501.16615); Liu & Deng, [2601.22447](https://arxiv.org/abs/2601.22447) | Feature-matching floor; weight-based feature identity | Verified |
| Davari et al. ICLR 2023, [2210.16156](https://arxiv.org/pdf/2210.16156v2.pdf); Csiszárik et al. 2021, [2110.14633](https://arxiv.org/pdf/2110.14633) | Representational vs functional similarity precedent | Snippet only |
| Elluru et al. 2026, [2603.25035](https://arxiv.org/abs/2603.25035); Faumi & Sumanathilaka 2026, [2610.37126](https://arxiv.org/abs/2610.37126) | Concurrent compression-interpretability work | Verified |

**Unverified items. Check them before citing:**

- **Marchisio et al., Language Confusion Benchmark (2406.20052).** This ID came from memory. It is a different paper from the Marchisio quantization paper you already cite.
- **EACL 2026 Findings paper on base-to-chat SAE transfer (2026.findings-eacl.96).** The PDF returned 404, so its title and authors are unknown.
- **arXiv 2608.04904.** Authors and venue are unknown.
- **Author lists for 2503.22329 and 2504.02732.**

### Scoop risks to check by hand this weekend

**Neurocomputing, "Feature survival under weight pruning: Sparse autoencoder diagnostics for compressed language models" ([ScienceDirect S0925231226022241](https://www.sciencedirect.com/science/article/pii/S0925231226022241)).** The page returned 403 when fetched. A search snippet says it includes **exploratory INT8/INT4 quantization probes**, and it looks like the journal version of Borobia et al. Get it through IIIT library access and check whether the probes are activation-only (low risk: cite it and differentiate) or include causal or functional tests on quantized models (high risk: narrow your claim to the multilingual, read-vs-write and restoration results).

**Gupte et al. 2507.15977.** The abstract mentions quantization as motivation, but the experiments may cover pruning only ([arXiv](https://arxiv.org/abs/2507.15977)). Read the experiments section. If it applies frozen SAEs to quantized models, cite it as the precursor to your setup and stress that you test per-feature function, not aggregate reconstruction.

Also check three things:

- Whether Duan has posted a v3 or a TMLR camera-ready that adds BOS. If so, the BOS finding drops to a footnote.
- A Semantic Scholar citation chase from Duan and from Deng et al.
- The BlackboxNLP 2026 and NeurIPS 2026 mechanistic-interpretability workshop accepted-paper lists. The lit-review notes did not browse these.

## Six attacks reviewers will make

1. **"Identity is trivial."** The paper compares a write-side metric with a read-side one, using a fixed decoder direction, a scale-invariant cosine and a 1,487-way top-1 test. Fix: add decoder-only (W_U·d_f) and random-direction baselines, margin/rank statistics, and retrieval against each feature's k nearest neighbours in decoder space (the methods notes propose all four; none is a published standard). If the decoder-only baseline already gives ~99% identity, drop the 99.7% figure and rely on the group-level causal results.
2. **"Incremental over Duan."** It uses the same model, SAE and quantizer family. Fix: lead with what Duan lacks, namely causal ablation, restoration, 27 languages and two model sizes, and state that the activation-strength result confirms Duan.
3. **"Broken operating point, unrealistic quantizer."** Legacy RTN INT4 puts Belebele below chance, and no deployed format is tested. Fix: make matched RTN and GPTQ the main results. If time allows, add GGUF Q4_K_M/Q4_0 through transformers' dequantizing GGUF loader, which supports gemma2, or bitsandbytes NF4. Either gives a standard HF module tree, so the SAE hooks still work ([HF GGUF docs](https://huggingface.co/docs/transformers/main/en/gguf); [HF quantization overview](https://huggingface.co/docs/transformers/main/en/quantization/overview)).
4. **"No behavioral language test."** The field standard for language-feature causality is output-language ID: fastText or GlotLID success, LCB-style pass rates, and a semantic check with LaBSE or chrF ([Chou et al.](https://arxiv.org/html/2507.13410v2); [CLaS-Bench](https://aclanthology.org/2026.findings-acl.1086.pdf)). Belebele is a comprehension test that mostly taps language-agnostic semantics, so the null is expected. Frame it that way rather than as a failure.
5. **"English-trained SAE, single layer, exploratory statistics."** Add one sentence citing Al Ghussin et al., and state the single-layer scope up front. Cut the "frozen prediction / confirmatory" bookkeeping from the main text.
6. **Presentation and anonymity.** The PDF has author names, the `[final]` option, and GitHub, HF and W&B links. One of the links contains a username. Reviewers will also be put off by the internal codes and audit tables. Switch to `\usepackage[review]{acl}`, remove all links, and upload anonymized code through OpenReview, which the NAACL guidelines require ([NAACL 2027 SRW author guidelines](https://naacl27-srw.github.io/author-guidelines.html)).

## Ten-day plan: harden one claim, then rewrite from scratch

**Venue logic.** EACL's direct-submission deadline is **15 Dec, 23:59 AoE**, which is 16 Dec at 17:29 IST. Notification is 5 Jan. Short papers get 4 pages and long papers 8, with unlimited appendices ([EACL 2027 SRW CFP](https://2027.eacl.org/calls/srw/)). NAACL's deadline is **11 Jan** and its notification is 8 Mar ([NAACL 2027 SRW](https://naacl27-srw.github.io/)). EACL decides before NAACL's deadline, so trying EACL first costs nothing. A rejected paper can go to NAACL six days later with reviews in hand. An *accepted* paper cannot go to another SRW, even if it is non-archival.

**Short vs long.** Choose a **4-page short paper** for EACL. One claim, one main figure and one table fit in 4 pages, and the existing material moves to appendices. Write an 8-page version only for NAACL, and only if new experiments (deployed formats, steering) give you a second contribution.

**Eligibility.** Decide the first author today. That person must be a current student with proof of status, and can be first author on at most one EACL SRW paper; exceeding the limit desk-rejects all of their submissions ([EACL CFP](https://2027.eacl.org/calls/srw/)). Co-authors may be non-students. All four authors need OpenReview profiles now, because new profiles can take time to be approved.

**Compute.** Gemma-2-2B in bf16 is about 5.2 GB of weights (2.6B parameters × 2 bytes), which is marginal on the 6 GB RTX 3050 once fake-quant copies and activations are added. Get back onto a 2080 Ti machine, or rent a single 24 GB GPU for the experiment days. Before planning reruns, check whether the F5 fingerprints and similarity matrices are saved in the private HF artifact dataset; they are not in the local repo.

| Day | Task | Priority | Compute |
|---|---|---|---|
| Sat 5 | Choose first author and venue; set up OpenReview profiles; fetch the Neurocomputing article and Gupte PDF; check Duan's latest version; get GPU access | Must | None |
| Sun 6 | Identity hardening: decoder-only W_U·d_f fingerprints, random-direction null, own-vs-best-other margin, rank, k-NN (k=10/50) candidate sets | Must | CPU if fingerprints are saved; otherwise re-run F5 fingerprints on a GPU (check past W&B runtime) |
| Mon 7 | Matched-noise control: Gaussian weight noise at INT4- and INT6-matched L2 error, recompute write-side cosine and group excess harm. **Decision gate:** fix the headline wording from the Day 6–7 results | Must | About 0.5–1 GPU-day, 2B model |
| Tue 8 | Output-language test: ablate a language's K64 features vs controls on FLORES prompts in that language, greedy decoding of 32–48 tokens, fastText/GlotLID rate. Run FP, INT6 and INT4 (matched RTN, GPTQ) on 6–9 languages | Strongly recommended | About 1 GPU-day |
| Wed 9 | Statistics pass: bootstrap CIs over sequences, R-threshold sweep from 0.5 to 0.99, BOS excluded throughout. Make matched RTN and GPTQ the main results. Draft the outline and abstract | Must | CPU |
| Thu 10–Sat 12 | Write the 4-page paper from a blank file in `[review]` mode, with one read-vs-write figure (survival curve vs causal-ratio and hardened write-side curves). Move the inventory, tiers, 9B, Llama and decomposition results to appendices | Must | None |
| Sun 13 | Cold read by someone outside the project; related work with the must-cite list; anonymization sweep of PDF metadata and supplementary code | Must | None |
| Mon 14 | Upload a complete submission plus proof of student status to OpenReview; polish | Must | None |
| Tue 15 | Buffer; final upload before AoE | Must | None |

Defer these to the NAACL revision:

- GGUF Q4_K_M/Q4_0 and bitsandbytes NF4 (about 1–1.5 days).
- A layer sweep at layers 5/12/19 in the same forward passes (about 0.5–1 day).
- A Gemma-3-1B replication with Gemma Scope 2 (about 1 day).

Do not start AWQ. AutoAWQ is archived, and its Gemma-2 support needed a patch ([vLLM docs](https://docs.vllm.ai/en/latest/features/quantization/auto_awq.html)).

## Proposed title and abstract sketch

**Title:** "Quantization Changes How Language Features Are Read, Not What They Write". An alternative is "Activation Survival Overstates Damage to Language Features under Weight Quantization".

**Abstract sketch** (fill in the bracketed numbers after Days 6–8):

> Interpretability audits of quantized models ask whether sparse-autoencoder (SAE) features keep their activations. We ask whether they keep their function. For language-selective Gemma Scope features in Gemma-2-2B and 9B, across 27 FLORES-200 languages and 8- to 4-bit weights, activation agreement collapses at 4 bits: [X]% of features pass the standard survival cutoff under GPTQ. Yet ablating a language's features still harms that language more than matched controls in 27/27 languages, and their write-side effects remain [stable beyond a matched-noise baseline]. Restoring full-precision feature activations repairs under 3% of the quantization loss gap, so the damage lies elsewhere. Activation-survival metrics therefore overstate functional damage to interpretable features. We also show that omitting BOS, which Gemma Scope excludes in training, inflates Gemma-2 perplexity 28-fold and deflates survival in prior work.

The sketch keeps only three or four numbers. It drops RQ numbering, test codes, legacy RTN and the tier analysis from the abstract.

## Conclusion

The paper's strength is causal evidence across 27 languages; its weakness is a headline built on a weaker retrieval metric. Pivoting from "99.7% identity" to "reads break, writes persist, and the features are not where the damage is" turns a claim reviewers can call trivial into one that answers the main limitation of the closest prior work. The decision gate on Mon 7 matters most. If the decoder-only and matched-noise baselines erase the write-side contrast, the paper still stands on the group ablation and restoration results. It should say so plainly rather than defend the 99.7% figure. Most of the gap to acceptance is writing, not experiments. Six of the ten days should go to rewriting, not to new runs.
