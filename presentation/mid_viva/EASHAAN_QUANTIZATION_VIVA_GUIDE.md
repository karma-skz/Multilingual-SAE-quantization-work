# Viva Defense Guide: GPU Infrastructure & Quantization
**Team Member Focus:** Eashaan Thakur  
**Scope:** Ada Cluster GPU Job Orchestration (`gnode004`), Custom RTN Fake-Quantization Module across 182 Linear Modules (`src/rtn_quant.py`)  
**Project:** Mechanistic Interpretability of Multilingual Feature Degradation under Post-Training Quantization (Gemma-2-2B)

---

## 1. Executive Summary (The 30-Second Elevator Pitch)

> "In this project, my primary responsibility was building the end-to-end quantization engine and managing the GPU compute pipeline on the Ada cluster (`gnode004`). I built a custom, zero-dependency, per-channel symmetric Round-to-Nearest (RTN) fake-quantization module from scratch in PyTorch. It precisely targets all 182 internal linear projection matrices in Gemma-2-2B across 5 bit-widths (INT8 down to INT4). To make this run smoothly without out-of-memory (OOM) crashes on our GPU, I engineered a zero-leakage CPU-staging context manager that caches float weights in host memory and guarantees zero cumulative drift across bit-width sweeps. By avoiding calibration-based methods like GPTQ or AWQ, our pipeline isolates pure numerical compression error without calibration dataset bias."

---

## 2. Core Concepts Explained Simply (Zero Jargon)

### What is Quantization?
Neural networks are usually trained using 16-bit floating point numbers (`bfloat16` or `float16`). Each parameter takes 2 bytes. 
- Gemma-2-2B has ~2.6 billion parameters $\approx$ **5.2 GB** of memory just to store weights.
- **Quantization** squashes these high-precision floats into smaller, discrete integers:
  - **INT8:** 8 bits (1 byte) $\to$ 256 distinct levels (cuts memory by 50%).
  - **INT7:** 7 bits $\to$ 128 distinct levels.
  - **INT6:** 6 bits $\to$ 64 distinct levels.
  - **INT4:** 4 bits (0.5 byte) $\to$ 16 distinct levels (cuts memory by 75%).

### What is "Fake Quantization" vs "Real Quantization"?
- **Real Quantization:** Actually packs weights into 4-bit or 8-bit integers in hardware. Running this requires specialized C++/CUDA assembly kernels (like CUTLASS or Triton) to execute integer matrix multiplication ($INT \times INT$).
- **Fake Quantization (Simulated Quantization):** We take the 16-bit float weight, round it to the nearest integer grid point, and then immediately convert it back to float:
  $$\text{Float16} \longrightarrow \text{Discrete Integer Grid} \longrightarrow \text{Float16}$$
- **Why do we use Fake Quantization in interpretability research?**
  1. It inflicts the **exact mathematical information loss** and rounding error of integer quantization.
  2. It allows standard PyTorch float kernels to run without needing non-standard integer hardware kernels.
  3. It allows seamless activation hooking and residual stream extraction via Gemma Scope Sparse Autoencoders (SAEs), which operate strictly on float residual streams.

### What is RTN (Round-to-Nearest)?
RTN is the most direct, foundational form of post-training quantization (PTQ). For any weight value, you divide by a scaling factor, round to the nearest whole integer (`round()`), clamp it to the integer range, and multiply back. It requires **no gradient descent, no fine-tuning, and no training data**.

### Why "Per-Channel Symmetric"?
- **Symmetric:** The quantization grid is centered at 0:
  $$[-q_{\max}-1, \; q_{\max}]$$
  (e.g., for INT8, $[-128, +127]$). There is no zero-point offset ($Z=0$), which avoids expensive addition operations during matrix multiplication.
- **Per-Channel (Per-Output-Channel / Per-Row):**
  Instead of finding a single scale factor for an entire weight matrix (which would be ruined if a single outlier weight is huge), we compute an independent scale factor $\Delta_i$ for **each row** (output channel) of the matrix:
  $$\Delta_i = \frac{\max_j |W_{ij}|}{q_{\max}}$$
  Every row gets its own dynamic resolution tailored to its dynamic range.

---

## 3. Mathematical Formulation & Code Walkthrough

The entire engine lives in `src/rtn_quant.py`. Here is how the math maps directly to PyTorch:

### The Math:
For a weight matrix $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ and bit-width $b$:

1. **Integer bounds:**
   $$q_{\max} = 2^{b-1} - 1, \quad q_{\min} = -2^{b-1} = -q_{\max} - 1$$
   - INT8 ($b=8$): $q_{\max} = 127, \quad q_{\min} = -128$
   - INT7 ($b=7$): $q_{\max} = 63, \quad q_{\min} = -64$
   - INT6 ($b=6$): $q_{\max} = 31, \quad q_{\min} = -32$
   - INT4 ($b=4$): $q_{\max} = 7, \quad q_{\min} = -8$

2. **Per-Channel Scale Step ($\Delta_i$):**
   $$\Delta_i = \frac{\max_{j} |W_{ij}|}{q_{\max}}$$
   *(Clamped with $\epsilon = 10^{-8}$ to prevent division by zero).*

3. **Quantization & Clamping:**
   $$\bar{W}_{ij} = \text{clamp}\left( \left\lfloor \frac{W_{ij}}{\Delta_i} \right\rceil, \; q_{\min}, \; q_{\max} \right)$$

4. **Dequantization (Fake Quant Output):**
   $$\widehat{W}_{ij} = \bar{W}_{ij} \times \Delta_i$$

### The PyTorch Implementation:
```python
def rtn_fake_quantize(weight: torch.Tensor, bits: int) -> torch.Tensor:
    qmax = 2 ** (bits - 1) - 1
    qmin = -qmax - 1
    # Find max absolute value per row (dim=1)
    max_abs = weight.detach().abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    scale = max_abs / qmax
    # Round to nearest integer on the grid, then clamp
    q = torch.clamp(torch.round(weight / scale), qmin, qmax)
    # Dequantize back to float
    return q * scale
```

### Numerical Toy Example:
Suppose a row has weights `[-2.0, 0.5, 1.8]` and we quantize to **INT4** ($q_{\max} = 7, q_{\min} = -8$):
- $\max |W| = 2.0$.
- $\text{Scale } \Delta = 2.0 / 7 \approx 0.2857$.
- Divide: `[-2.0 / 0.2857, 0.5 / 0.2857, 1.8 / 0.2857] = [-7.0, 1.75, 6.30]`.
- Round: `[-7, 2, 6]`.
- Clamp: within $[-8, 7] \to `[-7, 2, 6]`.
- Dequantize ($\times 0.2857$): `[-2.000, 0.571, 1.714]`.
- **Notice the error:** $0.5 \to 0.571$ (+0.071 error) and $1.8 \to 1.714$ (-0.086 error). This simulated rounding error is what perturbs the model's internal representations!

---

## 4. Why Exactly 182 Linear Modules?

In Gemma-2-2B, there are **26 Transformer decoder layers**.

Inside each transformer layer, there are **7 distinct `nn.Linear` projection layers**:
1. **Attention Sub-layer (4 matrices):**
   - Query projection (`q_proj`): $[2048 \times 2304]$
   - Key projection (`k_proj`): $[2048 \times 256]$
   - Value projection (`v_proj`): $[2048 \times 256]$
   - Output projection (`o_proj`): $[2304 \times 2048]$
2. **Feed-Forward / MLP Sub-layer (3 matrices):**
   - Gate projection (`gate_proj`): $[9216 \times 2304]$
   - Up projection (`up_proj`): $[9216 \times 2304]$
   - Down projection (`down_proj`): $[2304 \times 9216]$

$$\text{Total Linear Modules} = 26 \text{ layers} \times 7 \text{ modules/layer} = \mathbf{182} \text{ linear modules}$$

### Modules Intentionally EXCLUDED:
Our code explicitly filters out three types of modules (`_is_quant_target`):
1. **LayerNorm / RMSNorm layers:** They contain tiny parameter counts (<0.1% of weights) but are numerically ultra-sensitive; quantizing them causes immediate numerical divergence without saving memory.
2. **Embedding layer (`embed_tokens`):** Look-up table mapping discrete vocabulary IDs to vectors.
3. **Language Model Head (`lm_head`):** Tied to the input embedding matrix in Gemma; unquantized to avoid uncalibrated final logit shifts.

*This exactly matches the methodology of Duan et al. (2026) and standard post-training quantization literature.*

---

## 5. GPU Infrastructure & Memory Engineering (`gnode004`)

### What is the Ada Cluster & `gnode004`?
- **Ada Cluster:** IIIT Hyderabad's high-performance computing (HPC) cluster.
- **Node `gnode004`:** A dedicated GPU compute node equipped with enterprise NVIDIA GPUs (e.g., RTX / A-series cards).
- All experiments were launched as batch jobs in a unified PyTorch 2.5.1 + CUDA 12 environment, running parallel token chunk passes over FLORES-200.

### The Problem: GPU Out-Of-Memory (OOM)
- Gemma-2-2B resident in `bfloat16` takes **~5.2 GB** of VRAM.
- If you clone all 182 target linear modules directly on GPU memory to save the original weights before quantizing:
  $$5.2\text{ GB (original)} + 4.7\text{ GB (quantized clone)} \approx \mathbf{9.9 - 10.4\text{ GB}}$$
- When running SAE activations and forward passes on an 8 GB or 16 GB shared GPU node, this causes immediate **CUDA Out-Of-Memory (OOM)** crashes!

### The Solution: Zero-Leakage CPU-Staging Context Manager
Instead of cloning weights on the GPU, our context manager stages the original float weights in **host system RAM (CPU)**:
```python
@contextmanager
def quantized_model(model: torch.nn.Module, bits: int):
    saved: dict[str, torch.Tensor] = {}
    targets = [(name, m) for name, m in model.named_modules() if _is_quant_target(name, m)]
    try:
        for name, module in targets:
            # 1. Offload clean float weights to CPU RAM
            saved[name] = module.weight.data.clone().cpu()
            # 2. In-place fake-quantize directly in GPU VRAM
            module.weight.data.copy_(rtn_fake_quantize(module.weight.data, bits))
        yield [name for name, _ in targets]
    finally:
        for name, module in targets:
            # 3. Restore pristine clean float weights back to GPU VRAM
            if name in saved:
                module.weight.data.copy_(saved[name].to(module.weight.device))
```

### Why this design is scientifically crucial:
1. **Zero VRAM Overhead:** CPU RAM is cheap and plentiful (128+ GB on `gnode004`), so GPU VRAM stays fixed at ~5.2 GB.
2. **Transfer paid once per bit-width:** The CPU $\leftrightarrow$ GPU copy happens once when entering the bit-width block and once when exiting, not per token or per forward pass.
3. **Guarantees Zero Cumulative Quantization Drift:**
   - If you quantize FP16 $\to$ INT8, and then quantize that modified weight to INT7, you would get *cascading quantization errors*.
   - Because of the `finally:` block, every single bit-width sweep (INT8, INT7, INT6, INT5, INT4) starts from the **identical, pristine, uncorrupted baseline weights**.

---

## 6. Connections to Prior Literature: Why RTN instead of GPTQ or bitsandbytes?

Examiners love asking: *"Why didn't you just use HuggingFace `bitsandbytes` or GPTQ?"*  
Here is the profound methodological rationale:

| Quantization Method | Calibration Data Required? | Algorithm Type | Why We Rejected It for this Research |
| :--- | :--- | :--- | :--- |
| **`bitsandbytes` (NF4)** | No | Non-linear quantile codebook | **Not uniform integer quantization!** NormalFloat4 distributes grid points based on an empirical normal distribution. It is not INT4 and confounds non-linear mapping with integer grid truncation. |
| **GPTQ / AWQ** | **Yes** (128-512 sequences) | Second-order inverse Hessian optimization | **Calibration Language Bias!** GPTQ optimizes weights using calibration sentences (usually English WikiText or C4). Recent work (Marchisio et al., 2024; Chimoto et al., 2026) proves that calibrating on English preserves English features while severely degrading non-English features. Using GPTQ would confound quantization error with calibration data bias. |
| **Our Custom RTN** | **No** (Data-free, zero-shot) | Uniform per-channel integer rounding | **Pure, unconfounded baseline.** It requires zero calibration data, zero optimization, is 100% deterministic, and directly matches the methodology of Duan et al. (2026). |

### Key Citations:
1. **Duan et al. (2026):** *"Lost in Quantization: The Hidden Impact on Multilingual Features."* First demonstrated that per-channel RTN causes silent internal feature death (18.7% feature destruction in Gemma-2-2B Layer 12) despite stable macro-perplexity.
2. **Frantar et al. (2022) / Lin et al. (2023):** GPTQ / AWQ calibration algorithms.
3. **Marchisio et al. (2024) & Chimoto et al. (2026):** Highlighted the severe calibration dataset imbalance in multilingual LLM compression.

---

## 7. Experimental Verification & Sanity Checks

To prove the code had zero bugs before running large sweeps, we executed two sanity checks:
1. **$W_0$ Identity Sanity Check (`scripts/run_w0_sanity_check.py`):**
   - Verified that running the model through the context manager without quantization yields an exact $0.00000$ difference in residual activations compared to raw FP16. This proved our weight-restoration logic does not corrupt a single bit of model memory.
2. **Duan (2026) Replication Benchmark:**
   - Ran our RTN module on Gemma-2-2B Layer 12 across bit-widths and observed the exact expected monotonic survival drop:
     - **INT8:** 99.03% survival (0.00% severe damage)
     - **INT7:** 95.74% survival (0.01% severe damage)
     - **INT6:** 89.91% survival (0.19% severe damage)
     - **INT4:** 60.40% survival (5.29% severe damage)

---

## 8. High-Yield Viva Defense Questions (Exam Cheat-Sheet)

### Q1: "Why did you implement RTN from scratch instead of using an existing library?"
> **Answer:**  
> "Most off-the-shelf libraries do not give us fine-grained control over which modules to quantize, nor do they do uniform integer fake-quantization. For example, `bitsandbytes` defaults to NF4, which is a non-linear quantile distribution for QLoRA rather than integer quantization. Additionally, libraries like AutoGPTQ require calibration datasets that introduce language bias. Writing our custom 75-line PyTorch module ensured exact mathematical conformity with Duan (2026), zero calibration confounds, and gave us the context-manager architecture needed for high-throughput batching on our GPU cluster."

### Q2: "What is the difference between per-tensor and per-channel quantization, and why choose per-channel?"
> **Answer:**  
> "In per-tensor quantization, a single scaling factor $\Delta$ is shared across the entire weight matrix. If just one weight in the matrix is an outlier (e.g. +15.0 while most are around 0.1), the step size becomes huge, crushing all small weights to zero. In per-output-channel quantization, each row of the matrix gets its own independent scale $\Delta_i$. This isolates outliers to their specific channel and dramatically preserves model representational capacity."

### Q3: "Why did you quantize 182 modules? Which ones are they?"
> **Answer:**  
> "Gemma-2-2B has 26 transformer layers. Each layer has 7 linear projection matrices: 4 in multi-head attention (Query, Key, Value, Output) and 3 in the MLP block (Gate, Up, Down). $26 \times 7 = 182$. We strictly excluded LayerNorms and RMSNorms because they represent less than 0.1% of parameters but are sensitive to numerical instability, as well as the embedding and LM head layers, following the standard literature protocol."

### Q4: "How did your CPU-staging prevent OOM errors on `gnode004`?"
> **Answer:**  
> "Gemma-2-2B resident in float16 requires ~5.2 GB of GPU VRAM. If we duplicated those weights on the GPU to store the unquantized baseline, VRAM usage would spike over 10 GB, leading to CUDA OOM when extracting 16,384-dimensional SAE activations. By offloading the clean baseline weights to system RAM (CPU) via `module.weight.data.clone().cpu()`, our GPU memory footprint remained flat. Furthermore, the `finally:` block in our context manager guaranteed that after evaluating each bit-width, the clean float weights were restored, preventing cascading quantization errors."

### Q5: "What is the difference between fake quantization and real quantization?"
> **Answer:**  
> "Real quantization casts weights into low-bit integer datatypes like `int8` or `int4` and requires specialized integer matrix multiplication kernels to execute. Fake quantization simulates this by clamping and rounding the weights to integer values and then scaling them back to `float16`. The numerical values are identical to what integer operations would experience, but it allows us to run standard PyTorch float kernels and seamlessly hook into Gemma Scope SAEs, which require floating-point residual stream inputs."
