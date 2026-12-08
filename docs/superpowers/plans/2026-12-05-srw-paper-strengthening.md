# SRW Paper Strengthening Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the course report into (1) a 4-page short paper for the EACL 2027 SRW (deadline 15 Dec 2026, 23:59 AoE) and (2) an 8-page long paper for the NAACL 2027 SRW (deadline 11 Jan 2027), each resting on one claim that survives symmetric, null-controlled tests.

**Architecture:** Every new experiment reuses the existing F5 / functional-validation code in `scripts/g0/` and adds only flags or small analysis modules in `scripts/g0/srw/`. GPU jobs run on the Ada cluster (RTX 2080 Ti, as before); analyses run on CPU from saved outputs. Both papers live in `paper/srw/`, share one bibliography, one figure folder and one `numbers.tex` of macros, so a number changes in one place and both drafts update.

**Tech Stack:** Python 3.10, PyTorch, TransformerLens 3.9, SAE Lens 6.54, pytest; GlotLID (fastText) for language ID; pdflatex + bibtex with the ACL `acl.sty` in `[review]` mode.

**Spec:** `reports/SAE quantization paper lit review.md` (verdict, reviewer attacks, plan) plus the decisions below.

## Global Constraints

- Main model Gemma-2-2B, Gemma Scope 16k residual SAE at layer 12, BOS prepended and excluded from every statistic and edit (unchanged protocol).
- Primary quantizers in the papers: **matched (per-channel) RTN and GPTQ**. Legacy RTN appears only for the Duan comparison (its INT4 Belebele accuracy, 23.6%, is below 25% chance).
- Every headline number must be one `\newcommand` in `paper/srw/shared/numbers.tex`; a number that is not computed yet is written `\pending{...}` and renders in red.
- Submissions are anonymous: `\usepackage[review]{acl}`, no author names, no GitHub/HF/wandb URLs, no "IIIT"; code goes as an anonymized OpenReview supplement.
- EACL short paper: at most 4 pages of content; NAACL long paper: at most 8. References and appendices are unlimited.
- One first-authored paper per student per SRW; the first author must be a current student (proof of status uploaded).
- Every new analysis states whether it is exploratory; nothing is called confirmatory unless frozen before the run.

## Review Focus

1. **Asymmetric yardsticks.** "13% survive vs 99.7% identified" compares a read-side threshold with a write-side retrieval. Expected: every read/write comparison in the paper uses the same metric family on both sides (Task 2 test `test_symmetric_table_same_metric_both_sides`).
2. **Retrieval is trivial for any fixed direction.** Expected: identity retrieval is reported beside a random-direction null and a k-nearest-neighbour candidate set (Task 4 tests).
3. **Generic drift mistaken for quantization-specific damage.** Expected: a Gaussian weight-noise state with the same per-matrix error norm as INT4 is reported beside INT4 (Task 3 test `test_noise_matches_rtn_error_norm`).
4. **Anonymity leaks in PDF or supplement.** Expected: the build fails if names, repo URLs or the institute appear (Task 7 `check_anon.sh`).
5. **Pending numbers shipped.** Expected: the submission build fails while any `\pending` remains (Task 7 `check_pending.sh`).

---

## Phase A: before any experiment (5–6 Dec)

### Task 1: Admin, scoop checks, artifacts

**Files:**
- Create: `reports/srw/admin_checklist.md`

- [ ] **Step 1:** Choose the first author (current student; at most one first-authored paper per SRW). Create OpenReview profiles for all four authors. Record the decision in `reports/srw/admin_checklist.md`.
- [ ] **Step 2:** Check the scoop risks by hand and record one line per paper with its overlap and how the paper differs: (a) Neurocomputing PII S0925231226022241 ("Feature survival under weight pruning"; does it contain INT8/INT4 quantization probes?); (b) Gupte et al. arXiv 2507.15977 (quantization or only pruning?); (c) the newest arXiv version of Duan 2606.03002 (is BOS fixed?).
- [ ] **Step 3:** The F5 per-state outputs are already local in `/home/karma/Documents/ANLP/project/transfer_runs/func_inputs/`: `legacy_f5_a/` (FP, INT16), `legacy_f5_b/` (FP, INT6, INT4), `jobs/rtnm-f5-int64/` and `jobs/gptq-f5-int64/` (FP, INT6, INT4), `jobs/llama-f5/` (FP, INT16, INT6, INT4). Each state file is about 4.6 MB: per-feature read/write arrays, **not** the full fingerprint matrices `D` (checked 5 Dec). So Task 2 runs on CPU from these files (create a uv env with torch-cpu, numpy, pandas), and Task 4 needs the Task 3 GPU rerun. Matched-RTN and GPTQ INT16 floors are missing locally; take them from the HF dataset (`runs/gptq-extension/stage3_f5_gain/`) or use the legacy INT16 floor and say so.
- [ ] **Step 4:** Create branch `srw-paper`; commit the checklist.

```bash
git checkout -b srw-paper && git add reports/srw/admin_checklist.md && git commit -m "srw: admin checklist and scoop checks"
```

## Phase B: the gate on the headline (6–7 Dec)

### Task 2: Symmetric read/write analysis (CPU, saved outputs) — **Gate G1**

Asks: measured with the *same* yardstick on both sides, does quantization damage how a feature is read (encoder activation) more than what it writes (decoder effect)?

**Files:**
- Create: `scripts/g0/srw/__init__.py`, `scripts/g0/srw/symmetric.py`
- Test: `scripts/g0/tests/test_srw_symmetric.py`
- Output: `reports/srw/symmetric/report.md`, `reports/srw/symmetric/table.csv`

**Interfaces:**
- Produces: `floor_units(sim: np.ndarray, floor_sim: np.ndarray) -> np.ndarray` (drift in units of the INT16 floor: `(1 - sim) / median(1 - floor_sim)`); `above_floor_share(sim, floor_sim, q=0.05) -> float` (share at or above the q-quantile of the floor); `symmetric_table(states: dict[str, dict[str, np.ndarray]]) -> pd.DataFrame` with columns `state, side ∈ {read, write}, median, floor_units_median, above_floor_share, lo, hi` (95% bootstrap over languages).

- [ ] **Step 1: Write failing tests**

```python
def test_floor_units_identity_is_one():
    floor = np.full(100, 0.99); assert np.allclose(np.median(floor_units(floor, floor)), 1.0)
def test_above_floor_share_bounds():
    floor = np.linspace(0.95, 1.0, 100); assert above_floor_share(np.ones(10), floor) == 1.0
    assert above_floor_share(np.zeros(10), floor) == 0.0
def test_symmetric_table_same_metric_both_sides():
    t = symmetric_table(toy_states()); assert set(t.side) == {"read", "write"}
    assert t.groupby("state").size().eq(2).all()
```

- [ ] **Step 2:** Run `pytest scripts/g0/tests/test_srw_symmetric.py -v`. Expected: FAIL (module missing).
- [ ] **Step 3:** Implement the three functions. Read side = per-feature R1 (activation correlation); write side = per-feature W1 (fingerprint cosine). Floors for both = the INT16 state.
- [ ] **Step 4:** Run the tests. Expected: PASS. Then run `python -m srw.symmetric --f5 artifacts/... --out reports/srw/symmetric` for legacy, matched RTN and GPTQ at INT6/5/4.
- [ ] **Step 5: Gate G1 — record the verdict in `reports/srw/symmetric/report.md`:**
  - **G1-A (read drifts more, in floor units):** keep the framing "quantization changes how language features are read more than what they write".
  - **G1-B (both drift comparably):** drop the dissociation headline. Lead with the causal group results (27/27 ablation harm, INT4 amplification, 2.6% restoration) and present read/write as "both drift; activation survival thresholds are not comparable to effect thresholds".
  - **G1-C (write drifts more):** state that directly; activation survival then *understates* functional change, the opposite of the course report. Rewrite the abstract around it.
- [ ] **Step 6:** Commit.

### Task 3: GPU rerun of F5 with nulls (Ada, ~10 GPU-hours) — runs in parallel with Task 2

**Files:**
- Modify: `scripts/g0/phase1_func_f5_run.py` (flags `--save-fingerprints`, `--random-directions`, state `NOISE4`)
- Modify: `scripts/g0/gptq_ext/states.py` (add the noise state)
- Test: `scripts/g0/tests/test_srw_noise_state.py`

**Interfaces:**
- Produces: `gaussian_matched_noise(w: Tensor, w_q: Tensor, seed: int) -> Tensor` returning `w + ε` with `‖ε‖_F = ‖w_q − w‖_F` per weight matrix, i.i.d. Gaussian, seeded; state label `NOISE4` (matched to matched-RTN INT4); `f5_fingerprints_{label}.pt` holding `D` as float16 `[n_f, V]` for states FP, INT16, INT4, NOISE4 and the random-direction arm.

- [ ] **Step 1: Write failing tests**

```python
def test_noise_matches_rtn_error_norm():
    w = torch.randn(64, 32); wq = rtn(w, bits=4)
    wn = gaussian_matched_noise(w, wq, seed=0)
    assert torch.isclose((wn - w).norm(), (wq - w).norm(), rtol=1e-3)
def test_noise_is_seeded():
    assert torch.equal(gaussian_matched_noise(w, wq, 0), gaussian_matched_noise(w, wq, 0))
def test_restore_after_noise_is_exact():  # FP weights restored bit-identically after the state
```

- [ ] **Step 2:** Run them; expected FAIL. Implement; expected PASS.
- [ ] **Step 3:** Implement `--random-directions N`: for each sampled feature, also fingerprint N=3 random unit directions scaled to `‖d_f‖`, at the feature's positions and amplitudes, seeded by feature id. Implement `--save-fingerprints` (float16 to keep size ≈ 0.75 GB per state).
- [ ] **Step 4:** Smoke on Ada with `--max-features 20 --max-eval 20`; check the sham gate passes and that `NOISE4` FP-restore hash matches FP.
- [ ] **Step 5:** Full run, matched RTN arm: states FP, INT16, INT6, INT4, NOISE4; `--random-directions 3 --save-fingerprints`. Same for GPTQ INT4 (no noise arm needed). Upload outputs to HF with `hf_artifacts.py upload`.
- [ ] **Step 6:** Commit code + job manifest.

### Task 4: Hardened identity test (CPU, on Task 3 output) — **Gate G2**

**Files:**
- Create: `scripts/g0/srw/identity.py`
- Test: `scripts/g0/tests/test_srw_identity.py`
- Output: `reports/srw/identity/report.md`

**Interfaces:**
- Consumes: `f5_fingerprints_{label}.pt` (Task 3).
- Produces: `retrieval_stats(D_ref, D_q, candidates: np.ndarray | None) -> dict` with keys `top1, mrr, median_rank, median_margin` (margin = own cosine − best other cosine); `knn_candidates(D_ref, k: int) -> np.ndarray [n_f, k+1]` (each feature plus its k nearest FP neighbours); `dla_fingerprint(W_dec, W_U, final_norm_scale) -> Tensor` (decoder-only direct-logit baseline, no forward pass).

- [ ] **Step 1: Write failing tests**

```python
def test_retrieval_perfect_on_identical():
    D = torch.randn(50, 200); r = retrieval_stats(D, D, None); assert r["top1"] == 1.0 and r["median_rank"] == 1
def test_knn_chance_level():
    c = knn_candidates(torch.randn(50, 200), k=10); assert c.shape == (50, 11) and (c[:, 0] == np.arange(50)).all()
def test_margin_negative_when_swapped():
    D = torch.randn(2, 10); r = retrieval_stats(D, D.flip(0), None); assert r["median_margin"] < 0
```

- [ ] **Step 2:** FAIL → implement → PASS.
- [ ] **Step 3:** Report, for INT4 matched RTN, GPTQ and NOISE4: top-1 among all 1,487; top-1 within k=10 nearest FP neighbours (chance 1/11); median margin; the same for random directions; and DLA-vs-FP-fingerprint retrieval.
- [ ] **Step 4: Gate G2:** if random directions retrieve themselves as well as features (within 2 points at k=10), state in the paper that identity retrieval measures downstream stability of a fixed direction, not feature survival, and stop using it as headline evidence. If NOISE4 drift ≈ INT4 drift (cosine within 0.02), call the write-side drift generic weight-noise drift.
- [ ] **Step 5:** Commit.

## Phase C: a behavioural outcome (8–9 Dec)

### Task 5: Output-language ablation test (Ada, ~6 GPU-hours)

Asks: does removing a language's K64 group change *which language the model writes in*, and does that survive INT4?

**Files:**
- Create: `scripts/g0/srw/output_language.py`
- Test: `scripts/g0/tests/test_srw_output_language.py`
- Output: `reports/srw/output_language/report.md`

**Interfaces:**
- Consumes: existing K64 groups and control manifests (`reports/functional_validation/f4/`, the frozen group manifest used by `phase1_func_run.py`), `phase1_func_intervene` edit hook.
- Produces: `target_language_share(texts: list[str], lang: str, lid) -> float` (GlotLID label equals the FLORES code); job output `ol_{state}_{lang}.jsonl` with prompt id, condition ∈ {none, k64, control}, generated text.

- [ ] **Step 1: Write failing tests** — `test_share_all_target` (three target-language strings → 1.0 with a stub LID), `test_edit_hook_noop_when_alpha_one` (generation identical with α=1).
- [ ] **Step 2:** FAIL → implement → PASS.
- [ ] **Step 3:** Run: 27 languages × 50 FLORES devtest prefixes (first 16 tokens) × greedy 32 new tokens × {none, K64 removal, 3 control draws} × {FP, matched-RTN INT4, GPTQ INT4}. Edit applied at every generated position, BOS excluded.
- [ ] **Step 4:** Report the per-language drop in target-language share (K64 minus control), bootstrap over prompts, and the INT4/FP ratio. Pre-state the rule before looking: "FP effect positive in ≥ 20/27 languages" counts as a behavioural effect.
- [ ] **Step 5:** Commit; upload outputs to HF.

### Task 6: Statistics pass (9 Dec, CPU)

**Files:**
- Create: `reports/srw/stats_audit.md`

- [ ] **Step 1:** For each number that will appear in either paper, record the resampling unit, the interval, and whether the analysis is exploratory. Holm-correct the families in Tasks 2, 4 and 5.
- [ ] **Step 2:** Add a survival-threshold curve (share with R1 ≥ τ for τ ∈ [0.5, 0.99]) for read and write sides, from Task 2 data, so no claim depends on the single 0.9 cut.
- [ ] **Step 3:** Fill `paper/srw/shared/numbers.tex` from the reports; commit.

## Phase D: EACL short paper (drafting starts 5 Dec; finish 10–15 Dec)

### Task 7: Paper scaffold, shared numbers, anonymity and pending checks

**Files:**
- Create: `paper/srw/shared/{numbers.tex,macros.tex,references.bib}`, `paper/srw/shared/figures/`, `paper/srw/eacl-short/main.tex`, `paper/srw/naacl-long/main.tex`, `paper/srw/build.sh`, `paper/srw/check_anon.sh`, `paper/srw/check_pending.sh`

- [ ] **Step 1:** `build.sh <eacl-short|naacl-long>` builds with pdflatex/bibtex (copy of the course-report build) and then runs `pdftotext` page counting: fail if content pages exceed 4 (short) or 8 (long).
- [ ] **Step 2:** `check_anon.sh <pdf>` fails if `pdftotext` output matches `-i 'joshi|thakur|ravi|iiit|github|huggingface|wandb|karma'`.
- [ ] **Step 3:** `check_pending.sh <dir>` fails while `\pending` occurs in any `.tex` file.
- [ ] **Step 4:** Run `bash paper/srw/build.sh eacl-short && bash paper/srw/check_anon.sh paper/srw/eacl-short/main.pdf`. Expected: builds, anon check passes, pending check fails (drafts still have pending numbers).
- [ ] **Step 5:** Commit.

### Task 8: EACL short paper text (10–14 Dec)

- [ ] **Step 1:** After Gate G1/G2, choose the matching framing (title/abstract variants are drafted in `paper/srw/eacl-short/main.tex` comments).
- [ ] **Step 2:** Four content pages: Intro (claim + 3 contributions), Setup (½ page), Results (three findings, two figures max), Related work (short, positioned against Duan, Borobia, Gupte, Chou), Limitations. Everything else goes to the appendix.
- [ ] **Step 3:** Outside read by a non-author on 13 Dec; resolve every comment marked "unclear".
- [ ] **Step 4:** `check_pending.sh` and `check_anon.sh` pass; build the anonymized code zip (`git archive` of `scripts/g0` minus HF/wandb configs).
- [ ] **Step 5:** Submit on OpenReview by 14 Dec evening IST (buffer of one day before 15 Dec 23:59 AoE). Tag commit `eacl-srw-submitted`.

## Phase E: NAACL long paper (16 Dec – 11 Jan)

### Task 9: Real deployment formats (16–21 Dec)

- [ ] Quantize Gemma-2-2B with llama.cpp to `Q8_0`, `Q6_K`, `Q4_K_M` (CPU), load in HF via the gemma2 GGUF loader, and verify an F16 GGUF reproduces FP logits (max abs diff < 0.05, top-1 agreement ≥ 0.99). Also bitsandbytes NF4. Note that GGUF also quantizes embeddings.
- [ ] Rerun survival, K64 group ablation (Task 5 outcome) and F5 write side (Task 3 settings) for Q4_K_M and NF4.

### Task 10: Layer sweep (22–26 Dec)

- [ ] Repeat feature selection, K64 group ablation and the symmetric read/write analysis at Gemma Scope 16k layers 5 and 19 (one forward pass feeds all three hooks). Report whether the layer-12 pattern holds at the early and late layers, where language-specific units concentrate.

### Task 11: Second model family (27–31 Dec, optional)

- [ ] Gemma-3-1B with Gemma Scope 2 (16k residual, middle layer): selection, K64 ablation, INT4 matched RTN/GPTQ, symmetric analysis. If it does not fit by 31 Dec, keep Llama-3.2-1B as the cross-family check and say so.

### Task 12: Long paper and EACL feedback (1–11 Jan)

- [ ] Fold EACL reviews (5 Jan) into `paper/srw/naacl-long/main.tex`; 8 pages; add Tasks 9–11 results; re-run both checks; outside read 8 Jan; submit by 10 Jan. If EACL accepts the short paper, do not submit to NAACL SRW (one SRW only); continue toward a main-venue or workshop version instead.
