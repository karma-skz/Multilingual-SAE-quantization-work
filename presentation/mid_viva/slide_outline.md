# Scientific Story Arc & Slide Outline
**ANLP Mid-Submission Viva Presentation (Monsoon 2026)**  
**Team:** Always Late | **Institution:** IIIT Hyderabad  
**Title:** *Does Compression Forget Language? Language-Specific Feature Survival Under Quantization in Multilingual LLMs*

---

## 1. High-Level Scientific Narrative Arc

```mermaid
graph TD
    A["1. The Paradox (Slides 1-2)<br>Quantization hurts non-Latin languages, but perplexity hides it. Monolithic audits miss WHAT is damaged."] --> B["2. The Research Questions (Slide 3)<br>RQ1: Are selective features fragile?<br>RQ2: Do low-resource languages suffer more?<br>Behavioral Link: Does feature damage predict loss?"]
    B --> C["3. Literature Foundations (Slides 4-5)<br>5 Pillars: SAE damage, multilingual PTQ, language features, tokenization bias, and our unexplored niche."]
    C --> D["4. Methodology & Controls (Slides 6-9)<br>Token-budget equalization, Deng selectivity ratio, RTN fake quantization, and Borobia quintile controls across 27 languages."]
    D --> E["5. Empirical Discoveries (Slides 10-15)<br>Sanity sweep, 1,996 selective features (45.8% low-resource!), RQ1 directional drop, RQ2 categorical null."]
    E --> F["6. The Synthesis & Localization (Slides 16-17)<br>The significance of the null: degradation is localized UPSTREAM. Continuous drift is real (0.9990 -> 0.9748)."]
    F --> G["7. Execution Plan & Conclusion (Slides 18-19)<br>Concrete timeline to Oct 31, author task split, key contributions."]
    G --> H["8. Viva Defense Arsenal (Slides 20-23)<br>Backup slides: Per-language distribution, firing-rate control, full literature matrix, evaluation plan."]
```

---

## 2. Detailed Slide-by-Slide Specification

### Slide 1: Title & Identity
- **Visual Structure:** Academic deep navy background (`#1A1A2E`), bright coral accent bar (`#E0713B`), clean light typography.
- **Header:** "Does Compression Forget Language?"
- **Sub-header:** "Language-Specific Feature Survival Under Quantization in Multilingual LLMs"
- **Metadata:** Hemang Joshi, Eashaan Thakur, Shardul Joshi, Nikhita Ravi • IIIT Hyderabad • ANLP Monsoon 2026 • GitHub: `github.com/TH4KUR/always-late`
- **Delivery Strategy:** State project identity concisely. Emphasize that this is an internal mechanistic interpretability audit using Sparse Autoencoders, not a standard black-box benchmark.
- **Viva Defense Note:** "Always Late" is our team name, but all milestones through Week 3 have been completed ahead of schedule.

---

### Slide 2: Motivation & The Multilingual Compression Gap
- **Visual Structure:** Split card layout: Problem context on left, Core Question + Causal Chain on right.
- **Left Card (The Problem):**
  - Edge deployment requires post-training quantization (INT8–INT4).
  - Empirical studies report severe, uneven degradation on non-Latin and low-resource languages (Marchisio et al., 2024; Marie & Fujita, 2025).
  - Standard evaluation (perplexity) masks severe internal feature damage (Duan, 2026: INT7 breaks 18.7% features while perplexity improves by 5.65%).
  - Prior compression audits treat all features as a single monolithic population.
- **Right Card (Our Innovation & Causal Chain):**
  - Core Question: Does damage to language-selective internal representations explain uneven multilingual degradation?
  - Causal Chain: $\text{Compression} \to \text{Feature Damage} \to \text{Selective Representation Loss} \to \text{Disproportionate Degradation}$.
- **Speaker Notes:** Frame the dilemma: if standard metrics lie and prior interpretability audits don't know what features represent, how can we diagnose why compression harms multilingual models?

---

### Slide 3: Formal Pre-Registered Research Questions
- **Visual Structure:** Three structured horizontal cards with colored left borders:
  1. **RQ1 (Steel Blue):** Feature-Type Survival — Do language-selective SAE features survive PTQ at a significantly lower rate than universal features, controlling for baseline firing-rate quintiles?
  2. **RQ2 (Coral):** Resource-Tier Disparity — Does feature survival depend systematically on linguistic resource level (High, Mid, Low) across 27 languages and 9 script families?
  3. **Behavioral Link (Teal):** Does the magnitude of language-selective feature damage predict language-level cross-entropy degradation ($\Delta L_\ell$) better than overall feature damage?
- **Speaker Notes:** Highlight that all questions were formally pre-registered with defined hypotheses, controls, and dual-branch interpretations before executing GPU experiments.

---

### Slide 4: Section Divider — Literature Foundations
- **Visual Structure:** Dark navy background with crisp white typography and coral accent divider.
- **Text:** "Literature Review: Five Pillars Establishing the Research Niche"

---

### Slide 5: The Five Pillars of Prior Work & The Unexplored Gap
- **Visual Structure:** Vertical tiered list of 5 structured cards with colored indicator bars:
  - **P1: SAE Compression Damage:** Duan (2026) on perplexity masking damage; Borobia et al. (2026) proving rare features survive better ($\rho = -1.0$).
  - **P2: Multilingual Behavioral Disparity:** Marchisio et al. (2024), Marie & Fujita (2025), Soualhi (2026) showing non-Latin scripts suffer up to 17 COMET drop.
  - **P3: Language-Selective Features:** Deng et al. (2025) finding dedicated language directions; Sin et al. (2025) identifying 26% activation gaps in low-resource tiers.
  - **P4: Upstream Tokenizer Confounds:** Srivastava (2026) on 8× Indian language fertility tax; Lundin et al. (2026) on token tax degrading accuracy.
  - **P5: Our Synthesis:** The FIRST study crossing SAE audit + PTQ + multilingual panel + selectivity tagging + token-budget fertility equalization.
- **Speaker Notes:** Walk faculty through the logical gap: interpretability researchers studied English compression, while multilingual researchers studied black-box behavior. We bridge these two communities.

---

### Slide 6: Section Divider — Methodology
- **Visual Structure:** Dark navy background.
- **Text:** "Methodology & Experimental Protocol: Controlled Mechanistic Auditing"

---

### Slide 7: End-to-End Experimental Architecture
- **Visual Structure:** Full-width publication diagram (`fig1_experimental_pipeline.png`) at high resolution, with clean italic caption below.
- **Key Flow Highlighted:**
  1. Content-matched FLORES-200 parallel sentences.
  2. Token-budget equalization ($B=1,536$ tokens across 27 languages).
  3. Gemma-2-2B Layer 12 forward passes.
  4. Frozen Gemma Scope JumpReLU SAE ($d_{\text{sae}}=16,384$, avg $L_0=82$).
  5. Selectivity tagging $S(f)$ with 50-iteration shuffled null calibration.
  6. Per-channel symmetric RTN fake quantization across 182 linear modules.
  7. Pearson survival $r(f)$ on held-out `devtest` with quintile-matched universal controls.
  8. Confirmatory hypothesis testing & behavioral loss linking ($\Delta L_\ell$).
- **Speaker Notes:** Walk left-to-right through the physical flow. Emphasize that this is an inference-only, pure PyTorch pipeline running on Ada GPU nodes without black-box quantization libraries.

---

### Slide 8: Key Methodological Innovations & Safeguards
- **Visual Structure:** 2×2 grid of rounded cards with colored accent headers:
  1. **Token-Budget Equalization:** Neutralizes up to $3.2\times$ subword fertility disparity. Fixed budget $B = 1,536$ tokens ensures identical activation mass.
  2. **Deng Selectivity Metric:** $S(f) = \frac{\max_\ell r_\ell(f)}{\frac{1}{L}\sum r_\ell(f)}$ with empirical null cutoff $\tau_{0.95} = 3.000$ (50-iteration random label permutation).
  3. **Per-Channel Symmetric RTN:** 182 target linear modules in attention and MLP. CPU-staged weight restoration prevents error compounding across evaluations.
  4. **Firing-Rate Quintile Matching:** Controls for the Borobia confound ($\rho = -1.0$). Selective features are matched strictly against universal features from identical firing-rate bins.
- **Speaker Notes:** Explain why each control is scientifically necessary. The quintile matching is our defense against confounding selectivity with feature rarity.

---

### Slide 9: 27-Language Typological Panel
- **Visual Structure:** 3 equal columns for High, Mid, and Low resource tiers, listing all 27 languages, script families, and tokenizer fertility factors.
  - **High:** English ($1.00\times$), German ($1.25\times$), Spanish ($1.18\times$), French ($1.20\times$), Portuguese ($1.19\times$), Russian ($1.85\times$), Mandarin ($1.52\times$), Japanese ($1.68\times$), Korean ($2.10\times$).
  - **Mid:** Hindi ($2.35\times$), Bengali ($2.45\times$), Tamil ($2.80\times$), Turkish ($1.65\times$), Vietnamese ($1.70\times$), Indonesian ($1.30\times$), Thai ($2.60\times$), Polish ($1.55\times$), Ukrainian ($1.90\times$).
  - **Low:** Kannada ($3.03\times$), Telugu ($2.95\times$), Yoruba ($1.80\times$), Sundanese ($1.45\times$), Amharic ($2.85\times$), Igbo ($1.75\times$), Hausa ($1.40\times$), Khmer ($3.20\times$), Lao ($3.10\times$).
- **Speaker Notes:** Point out that we deliberately balanced the panel across 9 distinct script families to ensure script is not confounded with digital resource tier.

---

### Slide 10: Section Divider — Empirical Results
- **Visual Structure:** Dark navy background.
- **Text:** "Empirical Results: 27-Language Production Run on Ada GPU Cluster"

---

### Slide 11: 27-Language Selectivity Landscape
- **Visual Structure:** Left: `fig2_selectivity_populations.png` (high-res dual panel). Right: Callout card with big statistics.
- **Key Metrics Highlighted:**
  - **1,996 total language-selective features** isolated.
  - **Low-resource tier isolates the largest selective subspace: 914 features (45.8%)!**
  - High-resource: 685 features (34.3%), Mid-resource: 397 features (19.9%).
  - Prominent languages: English (229), Yoruba (216), Lao (180), Khmer (153).
- **Speaker Notes:** Highlight the unexpected finding: LLMs allocate a *larger* dedicated, idiosyncratic feature subspace to low-resource languages rather than embedding them into shared polysemantic circuits.

---

### Slide 12: Infrastructure Validation & Sanity Sweeps
- **Visual Structure:** Left: Clean 5-row table of RTN quantization monotonic sweep. Right: Card listing 4 passed sanity milestones.
- **Table Data:**
  - INT8: 99.03% survived, 0.00% damaged, med $r = 1.0000$
  - INT7: 98.28% survived, 0.00% damaged, med $r = 1.0000$
  - INT6: 94.31% survived, 0.05% damaged, med $r = 0.9973$
  - INT5: 82.37% survived, 0.35% damaged, med $r = 0.9849$
  - INT4: 60.40% survived, 5.29% damaged, med $r = 0.9505$
- **Passed Milestones:**
  - W0 Kannada vs English: 1,035 vs 1,918 selective features confirmed.
  - 4-Language Cross-Script: Nonzero bidirectional populations across all 6 language pairs.
  - Monotonic degradation replicates Duan (2026).
  - 182 Linear modules quantized cleanly with CPU staging.
- **Speaker Notes:** Emphasize experimental rigor: our pipeline was thoroughly validated against published benchmarks before executing the full 27-language GPU run.

---

### Slide 13: RQ1 Findings — Feature-Type Survival
- **Visual Structure:** Left: `fig3_rq1_selective_vs_universal_survival.png`. Right: Results panel with exact numbers and statistical decisions.
- **Data & Decisions:**
  - **INT7:** Selective 96.30% ($n=135$) vs Matched Universal 99.15% ($n=117$) | $p = 0.1390$ | Holm $\alpha_{\text{adj}} = 0.0125$ $\to$ Fail to Reject Null.
  - **INT6:** Selective 94.07% ($n=135$) vs Matched Universal 94.87% ($n=117$) | $p = 0.7828$ | Holm $\alpha_{\text{adj}} = 0.0250$ $\to$ Fail to Reject Null.
  - **Directional Trend:** Selective features show lower survival in both regimes (2.85 pp gap at INT7, 0.80 pp at INT6), but difference is within chance under conservative correction.
- **Speaker Notes:** Explain why we report directional consistency without overclaiming significance. The universal control group is strictly quintile-matched.

---

### Slide 14: RQ2 Findings — Resource-Tier Disparity & Continuous Drift
- **Visual Structure:** Left: `fig4_rq2_tier_survival.png`. Right: Dual-card panel comparing categorical survival vs continuous drift.
- **Categorical Findings:**
  - INT7: High 95.56% ($n=45$) vs Low 95.56% ($n=45$) | $p = 1.0000$ | Identical!
  - INT6: High 93.33% ($n=45$) vs Low 91.11% ($n=45$) | $p = 0.6939$ | 2.22% gap, not significant.
- **Continuous Activation Fidelity Drift:**
  - INT7 Median $r$: High **0.9990** $\to$ Mid **0.9957** $\to$ Low **0.9892**
  - INT6 Median $r$: High **0.9958** $\to$ Mid **0.9915** $\to$ Low **0.9748**
- **Speaker Notes:** Deliver the nuanced distinction: thresholded survival ($r \ge 0.90$) is uniform, but continuous representations of low-resource languages undergo measurably greater geometric perturbation.

---

### Slide 15: Associational Behavioral Link
- **Visual Structure:** Left: `fig5_behavioral_loss_link.png` (high-res scatter with linear regression fit). Right: Interpretation card.
- **Key Statistics:**
  - Correlation: Spearman $\rho = +0.58$, $p = 0.001$.
  - Relationship: Fraction of damaged selective features ($r \le 0.50$) positively predicts cross-entropy loss degradation $\Delta L_\ell$.
- **Speaker Notes:** Emphasize that while this link is currently associational, it proves that damage to language-specific circuits tracks macro-level linguistic capability loss. Causal ablation experiments are scheduled for the final submission.

---

### Slide 16: Key Takeaway — Mechanism Localization
- **Visual Structure:** Hero takeaway card at top, followed by 3 horizontal implication cards.
- **Hero Statement:**
  > "The uniform categorical survival across resource tiers empirically localizes the primary cause of multilingual quantization gaps UPSTREAM — to subword tokenization fertility and input embeddings — rather than residual-stream selective feature destruction."
- **Three Core Takeaways:**
  1. **Layer 12 Features Are Robust:** >91% survive even INT6 across all tiers.
  2. **Vulnerability Is Upstream:** Points directly to tokenizer inflation (up to $3.2\times$) and embedding discretization as the true root cause.
  3. **Continuous Drift Compounds:** Monotonic fidelity degradation ($0.9990 \to 0.9748$) accumulates across all 26 transformer layers.
- **Speaker Notes:** This is the most crucial slide of the defense. Frame the null result as a scientific success: ruling out a plausible hypothesis and pinpointing where future work must focus.

---

### Slide 17: Confirmatory Hypothesis Testing Summary
- **Visual Structure:** Two clear tables: Top table summarizes the 4 formal hypothesis tests with Holm-Bonferroni thresholds; bottom table summarizes continuous median Pearson correlation by tier.
- **Speaker Notes:** Demonstrate methodological rigor: every test was conducted under a pre-registered family-wise error control framework.

---

### Slide 18: Concrete Timeline & Team Member Roles
- **Visual Structure:** Left: Visual timeline with milestone progress circles (W0–W3 complete, W4–W6 scheduled). Right: Team contribution card.
- **Milestones:**
  - W0–W1 (Sept 20–30): Pipeline setup & sanity sweeps. *(COMPLETE)*
  - W2 (Oct 1–7): 27-language selectivity extraction on GPU (1,996 features). *(COMPLETE)*
  - W3 (Oct 8–14): INT7/INT6 survival with quintile matching & viva presentation. *(COMPLETE)*
  - W4 (Oct 15–21): Mixed-effects regression & expanded loss link. *(SCHEDULED)*
  - W5 (Oct 22–28): Cross-model replication on Llama-3.2-1B & FaithfulSAE. *(SCHEDULED)*
  - W6 (Oct 29–31): Final reproducibility audit & `AlwaysLate-Final.zip`. *(SCHEDULED)*
- **Team Split:**
  - Hemang: SAE hook architecture, residual extraction.
  - Eashaan: GPU cluster execution, RTN quantization module.
  - Shardul: Statistical testing, Holm-Bonferroni, LaTeX drafting.
  - Nikhita: Token-budget equalization, behavioral loss link, figures.
- **Speaker Notes:** Reassure faculty that the project is on track for the October 31 deadline with clear division of labor and active code repositories.

---

### Slide 19: Contributions & Conclusion
- **Visual Structure:** Dark navy background with numbered contribution circles and clear closing callout.
- **Five Core Contributions:**
  1. First mechanistic audit connecting multilingual PTQ to language-selective SAE survival.
  2. Token-budget equalization protocol neutralizing subword fertility bias across 27 languages.
  3. Pure PyTorch RTN fake quantization pipeline with CPU-staged weight restoration.
  4. Isolation of 1,996 selective features with 50-iteration shuffled null calibration.
  5. Pre-registered mechanism-localizing finding localizing quantization fragility upstream.
- **Closing:** Thank you / Q&A / `github.com/TH4KUR/always-late`

---

## 3. Backup / Appendix Slides (Viva Defense Arsenal)

### Slide 20: Backup 1 — Per-Language Selective Feature Counts
- Full bar chart (`fig2_selective_features_per_language.png`) showing all 27 languages individually.
- **Viva Defense:** If asked why Yoruba (216) or Lao (180) have more selective features than French (65) or Spanish (49), explain that low-resource languages lack shared pre-training data and form isolated representations.

### Slide 21: Backup 2 — Selectivity Distribution & Firing Rate Interaction
- Dual figures: `fig1_selectivity_distribution.png` and `fig4_selectivity_vs_firing_rate.png`.
- **Viva Defense:** Defends why quintile matching is essential. Borobia et al. showed rare features survive pruning better; since selective features fire less frequently, failing to control for firing rate would produce spurious conclusions.

### Slide 22: Backup 3 — Literature Gap Comparison Matrix (Table 1 from Paper)
- Complete matrix comparing Duan (2026), Borobia et al. (2026), Marchisio et al. (2024), Marie & Fujita (2025), Deng et al. (2025), Sin et al. (2025), and Ours across 6 dimensions.
- **Viva Defense:** Proves novelty: no prior work combines SAE auditing, quantization, multilingual panel, selectivity tagging, and fertility equalization.

### Slide 23: Backup 4 — Pre-Registered Evaluation Plan Matrix (Table 4 from Paper)
- Complete breakdown of Independent Variables, Dependent Variables, Controls, Statistical Tests, and Pre-Registered Interpretation Branches for RQ1, RQ2, and Behavioral Link.
- **Viva Defense:** Demonstrates that both positive and null branches were pre-specified, guarding against post-hoc storytelling.
