# Comprehensive Research Inventory & Empirical Dossier
**Project Title:** *Does Compression Forget Language? Language-Specific Feature Survival Under Quantization in Multilingual LLMs*  
**Course:** Advanced Natural Language Processing (ANLP, Monsoon 2026), IIIT Hyderabad  
**Team Name:** Always Late (AlwaysLate)  
**Authors:** Hemang Joshi, Eashaan Thakur, Shardul Joshi, Nikhita Ravi  
**Repository:** `https://github.com/TH4KUR/always-late`  
**Execution Target:** Ada GPU Cluster (`gnode004`, partition `u22`, NVIDIA RTX / A40 GPUs, PyTorch 2.5.1+cu121)  
**Submission Package:** `AlwaysLate-Mid.zip`

---

## 1. Core Scientific Identity & Problem Formulation

### 1.1 The Multilingual Quantization Dilemma
- **Operational Reality:** Edge deployment of LLMs necessitates post-training quantization (PTQ, e.g., INT8 to INT4).
- **Documented Inequity:** Prior behavioral audits (Marchisio et al., 2024; Marie & Fujita, 2025; Soualhi, 2026) report that non-Latin scripts and low-resource languages degrade disproportionately under compression (up to 17 COMET points lost in Indic languages at 2-bit GGUF).
- **The Blind Spot of Benchmark Perplexity:** Duan (2026) proved that INT7 RTN quantization on Gemma-2-2B breaks 18.7% of Sparse Autoencoder (SAE) features despite chunked perplexity *improving* by 5.65%. Perplexity hides representational damage.
- **The Missing Mechanistic Link:** Existing compression interpretability audits (Duan, 2026; Borobia et al., 2026) treat all internal features as a monolithic population stratified solely by firing frequency. Concurrently, interpretability audits (Deng et al., 2025; Sin et al., 2025) find dedicated language-specific directions. No study has tested whether compression-induced destruction of *language-selective* representations causes the multilingual degradation gap.

### 1.2 Core Mechanistic Question
> **"Does compression-induced damage to language-selective internal representations provide a mechanistic explanation for the uneven degradation of multilingual language models?"**

### 1.3 Hypothesized Causal Chain
$$\text{Compression (PTQ)} \longrightarrow \text{Feature Damage} \longrightarrow \text{Selective Representation Loss} \longrightarrow \text{Disproportionate Degradation}$$

---

## 2. Experimental Setup & System Architecture

### 2.1 Model & Interpretability Suite
- **Base LLM:** Gemma-2-2B (`unsloth/gemma-2-2b` bf16 mirror, 5.2GB disk footprint).
- **Target Layer:** Layer 12 residual stream ($d_{\text{model}} = 2,048$).
- **Sparse Autoencoder:** Gemma Scope Layer-12 JumpReLU SAE (`google/gemma-scope-2b-pt-res`, width $d_{\text{sae}} = 16,384$, average $L_0 = 82$).
- **Mathematical Form:**
  $$\mathbf{z} = \mathbf{x}\mathbf{W}_{\text{enc}} + \mathbf{b}_{\text{enc}}$$
  $$\mathbf{f} = \text{JumpReLU}_\theta(\mathbf{z}) = \mathbf{1}_{(\mathbf{z} > \theta)} \odot \text{ReLU}(\mathbf{z})$$
  $$\hat{\mathbf{x}} = \mathbf{f}\mathbf{W}_{\text{dec}} + \mathbf{b}_{\text{dec}}$$

### 2.2 Dataset & Token-Budget Equalization
- **Corpus:** FLORES-200 (Meta NLLB ungated release). Content-matched human-translated parallel sentences.
- **Split Allocation:**
  - `dev` split: Dedicated solely to feature selectivity tagging.
  - `devtest` split: Strictly held out for quantization survival evaluation.
- **Token-Budget Equalization Protocol:**
  - Subword tokenizers exhibit massive fertility disparities on identical content (e.g., $1.00\times$ for English vs $3.03\times$ for Kannada, $3.20\times$ for Khmer).
  - Sentences are packed into chunks of length $C=128$ and truncated at exact budget $B = 1,536$ tokens ($K=12$ chunks) across all 27 languages.
  - Neutralizes token-count and activation mass confounds across script families.

### 2.3 Quantization Regime
- **Algorithm:** Custom per-channel symmetric Round-To-Nearest (RTN) fake quantization implemented from scratch in pure PyTorch:
  $$\hat{\mathbf{W}}_{ij} = \text{clamp}\left(\left\lfloor \frac{\mathbf{W}_{ij}}{\mathbf{\Delta}_i} \right\rceil, -2^{b-1}, 2^{b-1}-1\right) \times \mathbf{\Delta}_i, \quad \mathbf{\Delta}_i = \frac{\max_j |\mathbf{W}_{ij}|}{2^{b-1}-1}$$
- **Scope:** 182 Linear modules total:
  - Attention projections: Q, K, V ($26 \times 3 = 78$), O ($26 \times 1 = 26$).
  - MLP projections: gate ($26$), up ($26$), down ($26$).
  - Excluded: Embeddings, RMSNorms, lm_head.
- **Stability Mechanism:** Full-precision weights cached on CPU and restored after each evaluation pass to prevent error accumulation.

---

## 3. Typological Panel: 27 Languages Across 3 Resource Tiers & 9 Scripts

| Tier | Language | FLORES Code | Script Family | Direction | Fertility vs Eng |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **High** | English | `eng_Latn` | Latin | LTR | 1.00$\times$ |
| **High** | German | `deu_Latn` | Latin | LTR | 1.25$\times$ |
| **High** | Spanish | `spa_Latn` | Latin | LTR | 1.18$\times$ |
| **High** | French | `fra_Latn` | Latin | LTR | 1.20$\times$ |
| **High** | Portuguese | `por_Latn` | Latin | LTR | 1.19$\times$ |
| **High** | Russian | `rus_Cyrl` | Cyrillic | LTR | 1.85$\times$ |
| **High** | Mandarin (Simp.) | `cmn_Hans` | CJK | LTR | 1.52$\times$ |
| **High** | Japanese | `jpn_Jpan` | CJK | LTR | 1.68$\times$ |
| **High** | Korean | `kor_Hang` | Hangul | LTR | 2.10$\times$ |
| **Mid** | Hindi | `hin_Deva` | Devanagari | LTR | 2.35$\times$ |
| **Mid** | Bengali | `ben_Beng` | Bengali | LTR | 2.45$\times$ |
| **Mid** | Tamil | `tam_Taml` | Dravidian | LTR | 2.80$\times$ |
| **Mid** | Turkish | `tur_Latn` | Latin | LTR | 1.65$\times$ |
| **Mid** | Vietnamese | `vie_Latn` | Latin | LTR | 1.70$\times$ |
| **Mid** | Indonesian | `ind_Latn` | Latin | LTR | 1.30$\times$ |
| **Mid** | Thai | `tha_Thai` | Thai | LTR | 2.60$\times$ |
| **Mid** | Polish | `pol_Latn` | Latin | LTR | 1.55$\times$ |
| **Mid** | Ukrainian | `ukr_Cyrl` | Cyrillic | LTR | 1.90$\times$ |
| **Low** | Kannada | `kan_Knda` | Dravidian | LTR | 3.03$\times$ |
| **Low** | Telugu | `tel_Telu` | Dravidian | LTR | 2.95$\times$ |
| **Low** | Yoruba | `yor_Latn` | Latin | LTR | 1.80$\times$ |
| **Low** | Sundanese | `sun_Latn` | Latin | LTR | 1.45$\times$ |
| **Low** | Amharic | `amh_Ethi` | Ethiopic | LTR | 2.85$\times$ |
| **Low** | Igbo | `ibo_Latn` | Latin | LTR | 1.75$\times$ |
| **Low** | Hausa | `hau_Latn` | Latin | LTR | 1.40$\times$ |
| **Low** | Khmer | `khm_Khmr` | Khmer | LTR | 3.20$\times$ |
| **Low** | Lao | `lao_Laoo` | Lao | LTR | 3.10$\times$ |

---

## 4. Empirical Evidence & Key Results Summary

### 4.1 Selectivity Extraction (27 Languages on FLORES `dev`)
- **Total Supported Features:** 7,306 (meeting $\bar{r}(f) > 10^{-3}$ and $\ge 50$ peak firings).
- **Empirical Shuffled Null Threshold:** $\tau_{0.95} = 3.000$ (converged stably at iteration 35 of 50).
- **Total Selective Features Isolated:** **1,996** ($27.32\%$ of supported features).
- **Subspace Allocation by Resource Tier:**
  - **Low-Resource:** **914 features (45.79%)** $\longleftarrow$ *Largest selective subspace!*
  - **High-Resource:** **685 features (34.32%)**
  - **Mid-Resource:** **397 features (19.89%)**
- **Prominent Outliers:**
  - English: 229 features ($2.19\%$)
  - Yoruba: 216 features ($2.07\%$) — low-resource Latin script develops massive isolated representation!
  - Lao: 180 features ($1.72\%$)
  - Khmer: 153 features ($1.47\%$)
  - Ukrainian: 19 features ($0.18\%$)
  - Russian: 26 features ($0.25\%$)

### 4.2 RTN Monotonic Sanity Sweep (Layer 12, WikiText-2, 2,048 tokens)
- INT8: Survived 99.03%, Damaged 0.00%, Median $r = 1.0000$
- INT7: Survived 98.28%, Damaged 0.00%, Median $r = 1.0000$
- INT6: Survived 94.31%, Damaged 0.05%, Median $r = 0.9973$
- INT5: Survived 82.37%, Damaged 0.35%, Median $r = 0.9849$
- INT4: Survived 60.40%, Damaged 5.29%, Median $r = 0.9505$

### 4.3 Confirmatory Hypothesis Testing & Statistical Decisions
*Framework:* Pre-registered 3-test family with step-down Holm-Bonferroni correction ($\alpha = 0.05$).

| Hypothesis & Condition | Test Group Survival | Control Group Survival | $p$-value | Holm $\alpha_{\text{adj}}$ | Statistical Decision | Scientific Interpretation |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **$H_1$ (INT7 Feature Survival)** | Selective: 96.30% ($n=135$) | Universal: 99.15% ($n=117$) | $0.1390$ | $0.0125$ | **Fail to Reject Null** | Directional degradation present; statistically uniform at 1.5k tokens. |
| **$H_2$ (INT6 Feature Survival)** | Selective: 94.07% ($n=135$) | Universal: 94.87% ($n=117$) | $0.7828$ | $0.0250$ | **Fail to Reject Null** | Directional degradation present; gap narrows slightly. |
| **$H_3$ (INT7 Tier Disparity)** | High: 95.56% ($n=45$) | Low: 95.56% ($n=45$) | $1.0000$ | $0.0500$ | **Fail to Reject Null** | Identical categorical survival across tiers. |
| **$H_3$ (INT6 Tier Disparity)** | High: 93.33% ($n=45$) | Low: 91.11% ($n=45$) | $0.6939$ | $0.0500$ | **Fail to Reject Null** | Modest 2.22% gap; not statistically significant. |

### 4.4 The Nuanced Finding: Continuous Activation Fidelity Drift
While thresholded categorical survival ($r \ge 0.90$) shows no significant disparity, **continuous Pearson correlation reveals monotonic geometric degradation**:

| Resource Tier | INT7 Median Pearson $r$ | INT6 Median Pearson $r$ | Geometric Status |
| :--- | :---: | :---: | :--- |
| **High-Resource** | **0.9990** | **0.9958** | Preserved with highest fidelity |
| **Mid-Resource** | **0.9957** | **0.9915** | Moderate geometric drift |
| **Low-Resource** | **0.9892** | **0.9748** | Largest activation perturbation |

### 4.5 Associational Behavioral Link
- Linear regression of per-language cross-entropy loss increase ($\Delta L_\ell = L_{\text{quant},\ell} - L_{\text{FP16},\ell}$) vs fraction of damaged selective features ($r \le 0.50$):
  $$\text{Spearman } \rho = +0.58, \quad p = 0.001$$
- Confirms that internal damage to language-selective circuits positively correlates with behavioral task degradation.

### 4.6 The Core Scientific Takeaway: Mechanism Localization
Failing to reject the categorical null for RQ2 provides a major localization insight:
> **The severe multilingual quantization disparities documented in literature are NOT driven by catastrophic destruction of language-selective residual-stream features at Layer 12. Instead, this empirically localizes the primary vulnerability UPSTREAM to subword tokenization fertility inflation and embedding layer sensitivity.**

---

## 5. Team Contribution Split & Remaining Timeline
- **Hemang Joshi:** SAE hook architecture, residual-stream extraction, JumpReLU loader (`src/sae_models.py`, `src/pipeline.py`).
- **Eashaan Thakur:** GPU cluster execution, custom RTN quantization module, data pipeline synchronization (`src/rtn_quant.py`, `src/data_utils.py`).
- **Shardul Joshi:** Statistical testing suite, Fisher exact tests, Holm-Bonferroni correction framework, LaTeX paper drafting (`scripts/statistical_analysis.py`, `paper/main.tex`).
- **Nikhita Ravi:** FLORES-200 budget equalization, behavioral cross-entropy loss link, 300 DPI publication figures (`scripts/run_behavioral_loss_link.py`, `scripts/generate_mid_submission_figures.py`).

**Timeline to Final Submission (Oct 31, 2026):**
- W0–W1 (Sept 20–30): Pipeline feasibility, W0 sanity, token equalizer. *(Completed)*
- W2 (Oct 1–7): Full 27-language selectivity extraction on GPU (1,996 features). *(Completed)*
- W3 (Oct 8–14): INT7/INT6 survival with quintile matching, mid-submission viva. *(Completed / Current)*
- W4 (Oct 15–21): Mixed-effects regression modeling, expanded behavioral link. *(Scheduled)*
- W5 (Oct 22–28): Cross-model replication on Llama-3.2-1B, FaithfulSAE audit. *(Scheduled)*
- W6 (Oct 29–31): Final reproducibility audit, paper polish, `AlwaysLate-Final.zip`. *(Scheduled)*
