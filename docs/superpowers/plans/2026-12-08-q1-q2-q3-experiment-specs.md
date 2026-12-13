# Experiment specifications for Questions 1, 2 and 3 (implementation-ready)

Written 2026-12-07 for the plan date 2026-12-08. Parent plan: `docs/superpowers/plans/2026-12-07-central-question-and-experiments.md` (section 2 = Questions 1-3, section 3 = queue B, C, E, F). Rules: `instructions.md` (GPTQ only, no invented numbers, no commits, anonymity, Opus only for analysis). This file is the PRE-REGISTRATION of Questions 1-3: every prediction, gate and decision rule below is written before any of the new data exist. Each job records the sha256 of this file in its meta file; if this file changes after a job has started, the change must be logged in `progress.md` with the reason, and the report must say which version applied.

Status: specification only. Nothing here has been run. Where a fact could not be verified in the code it is marked **OPEN** and collected in section 7.

---

## 0. What exists, what is reused, what is new

### 0.1 Verified facts from the code (read 2026-12-07)

| fact | where | consequence |
|---|---|---|
| Model loaded by Duan's `load_gemma_tl_model` via `HookedTransformer.from_pretrained_no_processing`, **bf16 on CUDA**, float32 on CPU | `third_party/duan2026/pristine/scripts/03_gemma_phase3_streaming_sweep.py`, called from `phase1_func_run.main` | residual rows are bf16; all new geometry is computed in float32 from the bf16 values |
| SAE = `gemma-scope-2b-pt-res-canonical`, `layer_12/width_16k/canonical`; encode = `sae.encode(acts.float())` (their `encode_sae`); JumpReLU, thresholds in `sae.threshold`; local copy of thresholds `reports/phase1/sae_thresholds.csv` | `phase1_run.py` l.244, `extract_sae_thresholds.py` | active = `a > 0` exactly (a JumpReLU output is 0 or at least theta_f) |
| Split point: `lower = model(tokens, stop_at_layer=13)` (= `blocks.12.hook_resid_post`), `upper = model(resid, start_at_layer=13)` | `phase1_func_run.main` l.422-423 | the same pattern gives layers 6 and 18 (`stop_at_layer=7`/`19`) |
| The SAE hook assert is `getattr(sae.cfg, "hook_name", None) or f"blocks.{LAYER}.hook_resid_post"`: if the installed sae-lens keeps the hook name elsewhere (for example `sae.cfg.metadata.hook_name`), **the assert is vacuous** | `phase1_func_run.main` l.417-418 | new runners need an independent hook gate (section 2.7) |
| Batches: `p1.make_batches(data, bos, "mask", pad, 256, batch_size=32, max_tokens=1024)`; `valid` = content positions only (never BOS, never padding); right padding | `phase1_lib.make_batches`, `phase1_func_run.main` l.443 | BOS is never edited and never a statistic in the existing restoration numbers |
| Scoring: `p1.chunked_nll(logits, tokens, valid)` = float32 log-softmax, sum of -log p over target positions t >= 1 with `valid[t]` (so the first content token, predicted from the BOS position, IS scored) | `phase1_lib.chunked_nll` | the first content token cannot be repaired by any content-only patch (its logits come from the unpatched BOS position) |
| Restoration edit kinds `donor` (group features), `donor_error` (error term), `donor_resid` (whole residual) with the FP model's residual rows (bf16, host) and sparse SAE activations | `phase1_func_intervene.apply_edit`, `phase1_func_run.DonorCache/build_donor_cache` | `x_all + x_err - x_q = x_fp`; edited rows are cast back to bf16 (`out[valid] = x_new.to(resid.dtype)`) |
| Existing rescue jobs: `--precisions 4|6 --preset floor --rescue K64 --split eval --n-eval 300 --panel` (246 configs, 3600 s for INT4, 1598 token-passes/s, peak 9.46 GB) | `transfer_runs/func_inputs/jobs/gptq-func-rescue-int4/meta_lm_eval.json` | throughput reference: one config over one language (300 sentences) is about 10 s; one config over all 27 languages about 4.6 min |
| Eval ids: `ft.lm_ids(1012, 150, 300, 0)["eval"]` of FLORES **devtest** (300 ids, the same ids in every language) | `phase1_func_tasks.lm_ids`, `reports/functional_validation/evaluation_freeze_lm.json` | all new restoration and geometry runs use exactly these 300 ids |
| Groups and controls: `reports/functional_validation/groups_manifest.json` (source sha256 `2f0422c2...` = `selectivity.pt` of `p1-mask/eq`, built from FLORES **dev**); K64 = first 64 of `groups[code]["all"]`; activity-matched control draws `controls[code]["K64"]` (R = 5 in the manifest, the old jobs used the first 3) | `phase1_func_groups.build_manifest`, `build_configs` | feature selection never saw devtest |
| `selectivity.pt` (sha256 `2f0422c2c4c4...`) exists locally at `~/.cache/anlp-always-late/phase1_runs/p1-mask/eq/selectivity.pt`; the Ada copy was lost in the 2026-11-01 cleanup | progress.md | must be copied to Ada before any job (section 6.1) |
| Share-of-gap metric = `phase1_func_analysis.rescue_effect` + macro in `analyse` (formula in section 2.4); fractions only where the 2.5 % bootstrap bound of the gap exceeds 0.02 nats/token | `phase1_func_analysis.py` l.171-260 | **at GPTQ INT6 every language's gap is 0.002-0.011 nats/token** (`analysis_gptq_rescue/rescue.csv`), so no INT6 share is defined: INT6 restoration can only be reported as raw nats/token |
| `phase1_func_run.py`, `phase1_func_intervene.py`, `phase1_lib.py`, `phase1_func_groups.py`, `phase1_func_tasks.py` are sha256-pinned in `reports/functional_validation/evaluation_freeze_lm.json` (current files still match) | freeze file | **never edit them**; import them. `evaluate_precision` rejects unknown kinds (`validate_configs` checks `fi.KINDS`), so new edit types need a new engine (WP0) |
| GPTQ weights come only through `gptq_ext/run_with_weights.py` (wrap mode of `run_gptq.sbatch`): it patches `their_code.build_namespace` so that `env["quantize_rtn_per_output_channel_tl"]` becomes a `LazyQuantizer`; `bits_hint` reads `--bits/--precisions/--states` of the entry point and prebuilds those artifacts inside the patched `clone_state_to_cpu` | `gptq_ext/run_with_weights.py`, `gptq_ext/states.py` | new entry points must (a) call `tc.build_namespace` through the module attribute, (b) call `env["clone_state_to_cpu"](model)` right after loading and store it as `env["original_state_cpu"]`, (c) name their state list `--precisions` |
| Frozen artifact hashes: GPTQ INT4 `e595f8af1cb4...` in `reports/gptq_extension/artifact_hashes.json`; GPTQ INT6 is NOT frozen there; the old job recorded `2f6bb0b908d6...` (`jobs/gptq-func-rescue-int6/weights_manifest.json`) | files listed | INT6 hash is checked after the job against `2f6bb0b908d69e9eafaa44d7f4126416e985ee3fdedf77f54f71f5af92be6b58` |
| Per-language FP fidelity (FVU, L0, rms norm) exists per language only (`analysis_gptq_rescue/fidelity.csv`); per-sentence FVU is not saved anywhere | `phase1_func_run.evaluate_precision` (`fidelity` sums per language) | the within-language FVU test needs per-sentence fidelity from job J1 |
| wandb helper `g0_wandb.G0Logger.start(project=, name=, config=, out_dir=)`: resumable via `wandb_run_id.txt`, disabled by `G0_WANDB=0`, never raises | `scripts/g0/g0_wandb.py` | reuse; offline mode on compute nodes (OPEN-2) |
| No Gaussian weight-noise state (NOISE4) exists in code | grep | prediction P5 of the open-questions note cannot be tested in these jobs; it belongs to experiment D |
| No GlotLID / fastText code exists in the repo | grep | Q3 LID is new code (WP7) |
| E1 sets (GPTQ INT4, Holm with control-draw SE, `holm_dE_tot`): **decrease D3 = {eng_Latn, por_Latn, sun_Latn}**; flat = {deu, fra, pol, kan, ibo, hau}; **increase U18 = {spa, rus, zho, jpn, kor, hin, ben, tam, tur, vie, ind, tha, ukr, tel, yor, amh, khm, lao}** | `out/srw/e1_amplification/gptq_int4/language_level.csv` | Q3 groups are fixed from this file now; pol is in the flat set and enters only the secondary set D4 = D3 + pol |

### 0.2 Reuse map

| need | reuse (import, unchanged) | new |
|---|---|---|
| data, batches, NLL | `phase1_data.read_flores_split/encode_sentences/load_roster`, `phase1_func_tasks.lm_ids`, `phase1_lib.make_batches/chunked_nll/SparseRows` | - |
| existing restoration kinds | `phase1_func_intervene.apply_edit` kinds `donor`, `donor_error`, `donor_resid`, `ablate`, `sham`; `phase1_func_run.build_donor_cache`, `run_gates` | generic "add a per-token vector" engine with extra statistics, BOS and multi-layer donor caches (WP0) |
| share of gap, bootstrap | `phase1_func_analysis.Run/pooled/draws/_boot/_ci/rescue_effect` | wrapper that computes the same quantity for any config name, plus language-cluster CIs and contrasts (WP0 `gap_stats.py`) |
| Holm, bootstrap p | `srw.e1_amplification.holm/boot_p_two_sided/pct_ci` | - |
| GPTQ weights | `run_gptq.sbatch wrap` + `run_with_weights.py` (unchanged) | entry points `srw.q1_run:main`, `srw.q2_run:main`, `srw.q3_run:main` |
| controls | `groups_manifest.json` (activity-matched), `phase1_func_groups.pool_ids/dev_view` | random-64 and norm-matched-64 selection (WP3) |
| wandb | `g0_wandb.G0Logger` | per-job config/summary payload |

---

## 1. Questions and the one-line goal of each experiment

- **Q1** (central, recommended): Can a sparse autoencoder localize weight-quantization damage at all? Experiments B (per-token geometry), C (restoration variants), E (restoration controls), plus the CPU FVU analysis.
- **Q2**: Is the restorable 4-bit damage at layer 12 language-specific and low-rank, but not aligned with the language features? Experiment E3 (mean-shift and low-rank corrections fitted on FLORES dev, evaluated on FLORES devtest).
- **Q3**: Why does 4-bit ablation harm drop for eng, por and sun (and pol)? Output-language check inside experiment F with GlotLID; F also serves as the validity check of loss-based harm.

---

## 2. Shared definitions (used by all three questions)

### 2.1 Model, SAE, states
- Gemma-2-2B (`gemma-2-2b`), TransformerLens 3.9.0, bf16 weights on the RTX 2080 Ti; Gemma Scope `gemma-scope-2b-pt-res-canonical` `layer_12/width_16k/canonical` (d = 2304, F = 16384).
- States: `FP`; `INT4` = GPTQ 4-bit artifact (sha256 must equal `e595f8af1cb47de7f01b42c1b646bdc5f3b076f52d34ec1ed64430e9045b3ae5`); `INT6` = GPTQ 6-bit artifact (sha256 must equal `2f6bb0b908d69e9eafaa44d7f4126416e985ee3fdedf77f54f71f5af92be6b58`). Built in-job by `LazyQuantizer` from the frozen calibration pool (`FROZEN=1,RECORD=1`). One GPTQ calibration seed only (experiment D adds seeds): every result below is conditional on this artifact.
- Weight order inside a job: load FP, `original_state_cpu = clone_state_to_cpu(model)` (prebuilds the artifacts), FP passes, then for each quantized state `restore(); quantize(model, bits=b)`; `restore()` at the end.

### 2.2 Data
- Languages: the 27 FLORES-200 codes of `reports/g0/phase1_languages.json`, in roster order.
- **Eval set** (all restoration, geometry, NLL): FLORES devtest, ids `E = lm_ids(1012, 150, 300, seed=0)["eval"]` (300 ids, identical in every language; identical to the old rescue jobs).
- **Fit/selection set** (Q1-E control selection, Q2 fitting): FLORES dev, ids `F = lm_ids(997, 0, 300, seed=0)["eval"]` (the first 300 of the hash order of the 997 dev ids). FLORES dev and devtest are different sentences by construction; a string-level disjointness check per language is a gate (section 2.7, G-DISJ).
- Tokenization: `encode_sentences(tok, lines)` (no special tokens), truncation at 256 content tokens, BOS prepended (`mask` regime).
- **Batching for eval must be byte-identical to the old jobs**: `make_batches(data, bos, "mask", pad, 256, 32, 1024)` with `data = {roster index: encoded sentences at ids E}` in roster order. Any other batching breaks the bit-level bridge to the old files.

### 2.3 Token handling (BOS)
- BOS is excluded from every statistic and every edit (`valid` mask), exactly as in the existing numbers (10.8 / -4.4 / 41.4 %). Justification: (i) comparability with the existing numbers; (ii) Gemma Scope's own protocol excludes BOS; (iii) the BOS residual of Gemma-2 is a massive-activation outlier, so any norm or angle that includes it is dominated by one row.
- Consequence stated in every report: content-only patches leave the BOS row at its quantized value, and the prediction of the first content token (made at the BOS position) is never repaired. Q1 adds two explicit BOS configurations (`bos_only`, `full_bos`) so that the size of this choice is measured, not assumed.
- Padding: right padding; padded positions are never edited or scored (causal model, so they cannot influence earlier positions).

### 2.4 The share of the 4-bit loss gap recovered (identical to the existing 10.8 / -4.4 / 41.4 %)
For a quantized state q, language l, sentence positions i = 1..n (n = 300), scored tokens N_i (`ntok`, valid target positions t >= 1), summed NLL L^s_c(i) in state s under configuration c (`none` = unedited):

- gap_l = sum_i [L^q_none(i) - L^FP_none(i)] / sum_i N_i
- rec_l(c) = sum_i [L^q_none(i) - L^q_c(i)] / sum_i N_i (negative = the edit makes the quantized model worse)
- share_l(c) = rec_l(c) / gap_l, **defined only if** the 2.5 % percentile of the bootstrap distribution of gap_l exceeds 0.02 nats/token
- macro(c) = mean of share_l(c) over the languages where it is defined
- sentence-position CI: B = 2000 draws, seed 0, `draws(300, 2000, 0)` index vectors shared by ALL languages, states and configurations (a draw resamples whole translations); per draw macro_b = mean_l rec_l^b / gap_l^b; percentile 2.5/97.5. This is exactly `phase1_func_analysis.rescue_effect` + `analyse`.
- language-cluster CI (new, reported next to it): resample the defined languages with replacement (B = 2000, seed 1) and average their point shares.
- paired contrast between configurations c1, c2: d_b = macro_b(c1) - macro_b(c2) on the same draws; CI percentile; two-sided p = `e1.boot_p_two_sided(d_b, 0)`.
- interaction (non-additivity) of a split c = c_a + c_b: I = macro(c) - macro(c_a) - macro(c_b), on paired draws.
- Raw recovered amounts rec_l(c) (nats/token) are always reported; at INT6 only raw amounts are reported (no share is defined, see 0.1).
- The FP `none` NLL is recomputed INSIDE every job on the same batches (not taken from the old file); the old file is used only for the bridge gate G-BRIDGE.

### 2.5 Geometry quantities (per valid token t; all float32 from bf16 rows; sign convention FP minus quantized)
- x_fp, x_q: layer-12 residual rows; a_fp = enc(x_fp), a_q = enc(x_q) (JumpReLU codes); r(a) = a W_dec + b_dec; e = x - r(a).
- dx = x_fp - x_q; dr = (a_fp - a_q) W_dec (b_dec cancels); de = e_fp - e_q = dx - dr (identity checked, G-ID).
- Norms: |dx|, |dr|, |de|, each also divided by |x_fp|; ratio rho_r = |dr| / |dx|.
- Angles: cos(dr, de), cos(dr, dx), cos(de, dx) (tokens with |dx| = 0 or |dr| = 0 are excluded and counted).
- Energy split: |dx|^2 = |dr|^2 + |de|^2 + 2<dr, de>; shares s_r, s_e, s_x (sum to 1).
- Feature sets at t: A = {f : a_fp > 0 and a_q > 0} (amplitude change), F+ = {a_fp > 0, a_q = 0} (switched off by quantization), F- = {a_fp = 0, a_q > 0} (switched on), F = F+ u F-, S = A u F (union of active sets).
- dr_amp = sum_{f in A} (a_fp - a_q)_f d_f; dr_flip = sum_{f in F} (a_fp - a_q)_f d_f; dr_on, dr_off likewise; dr = dr_amp + dr_flip exactly (features inactive in both contribute 0).
- Flip shares: phi_flip = |dr_flip|^2 / |dr|^2, phi_amp, phi_cross = 2<dr_amp, dr_flip> / |dr|^2 (sum to 1); cos(dr_flip, de), cos(dr_amp, de).
- Counts per token: |A|, |F+|, |F-|, L0_fp, L0_q. Threshold margins (optional, OPEN-1): for f in F, m_f = (pre_f - theta_f)/theta_f in the state where f is inactive; share of flips with |m| < 0.1.
- Aggregation: per language, the median over tokens AND the token-pooled value (cos_pool = sum <dr,de> / sqrt(sum |dr|^2 sum |de|^2), which is the per-token analogue of the earlier "implied cosine"). Macro = median over the 27 languages of the per-language value. CI: two-stage cluster bootstrap (resample languages, then sentences within each language), B = 2000, seed 2.

### 2.6 Statistics conventions
- Resampling unit: sentence position (paired across languages) for per-language and macro restoration shares (as in the existing numbers); language cluster for any claim that generalizes over languages; two-stage (language, then sentence) for geometry medians; FLORES sentence id for Q3 (prompts are translations, so a draw resamples ids across all languages).
- Seeds: bootstrap 0 (sentence), 1 (language), 2 (two-stage), 3 (Q3 prompt ids); random subspaces and random feature draws seeded by `common.seed_for(base, lang, batch_index, config_name)` (sha256, as `phase1_func_run._seed`).
- Holm (alpha 0.05) within each pre-declared family (listed per question); everything outside a family is descriptive.
- Every analysis in this file is labelled **exploratory, pre-registered** (rules frozen before data, but the cohort and the 27 languages were examined before). Nothing is called confirmatory.

### 2.7 Gates shared by all runners (abort = `GateError`, written to `gates.json` before raising)
- **G-SPLIT** (abort): `run_gates` of `phase1_func_run` on a probe batch: split equals full forward bitwise; identity edits bitwise.
- **G-HOOK** (abort): `model.run_with_cache(tokens, names_filter="blocks.12.hook_resid_post")` equals `lower(tokens)` bitwise on the probe batch (likewise for layers 6 and 18 in J1). Independent of the possibly vacuous `sae.cfg.hook_name` assert.
- **G-THR** (abort): `sae.threshold` equals `reports/phase1/sae_thresholds.csv` (`extract_sae_thresholds.read_thresholds`) to float32 equality; every non-zero entry of `enc(x)` on the probe batch is >= its threshold.
- **G-FVU** (abort if > 1e-4 relative): FP per-language FVU of the eval set equals `analysis_gptq_rescue/fidelity.csv` (computed by the same code on the same tokens). Catches a wrong SAE, wrong layer, a normalisation change in sae-lens, or wrong data.
- **G-ART** (abort): artifact sha256 equals the frozen INT4 value (the wrapper enforces it); INT6 is recorded and compared after the job (G-ART6, report-level).
- **G-STATE** (abort): after `quantize`, at least one target parameter differs from `original_state_cpu`; after `restore`, all equal (catches FP/quantized passes mixed up).
- **G-DONOR** (abort): the FP donor cache is rebuilt for the probe batch after the quantized pass ends (`restore()` first) and equals the stored rows bitwise; in the FP state, `full` with the FP donor gives logits bitwise equal to `none`.
- **G-DISJ** (abort): for every language, no FLORES dev sentence string at ids F equals any devtest string at ids E (after whitespace normalisation).
- **G-BRIDGE** (stop-and-investigate, not abort): per-sentence `none` NLL of FP and INT4 equals the old files (`func_inputs/legacy_eval/func_lm_eval_FP.pt`, `jobs/gptq-func-rescue-int4/func_lm_eval_INT4.pt`) bitwise; macro shares of `all`, `error`, `full` reproduce 0.108 / -0.044 / 0.414 to within 0.002. If this fails, nothing new is interpreted until the cause is found (environment, batching, artifact).
- The sha256 of this spec file, of every `scripts/g0/srw/*.py` used, and of the pinned files is stored in the meta file.

---

## 3. Question 1: can an SAE localize weight-quantization damage at all?

### 3.1 (a) Question, predictions, decision rules (pre-stated)

**Question.** When GPTQ moves the layer-12 residual, does the JumpReLU code change by more than the residual and in a direction that the error term cancels, so that restoring the code alone (11 %) or the error alone (-4 %) cannot repair what the whole state repairs (41 %)? And is the restorable damage inside the span of the active dictionary directions?

**Predictions (from `research_notes/SAE quantization open questions/our_data_candidates.md`, adopted unchanged):**
- P1 (geometry): macro per-token median cos(dr, de) < -0.3 at INT4 and < -0.5 at INT6; median rho_r = |dr|/|dx| > 1 at INT6.
- P2 (flips): token-pooled phi_flip >= 0.50 at INT6 and >= 0.35 at INT4; cos(dr_flip, de) < cos(dr_amp, de) (more anti-aligned).
- P3 (restoration, INT4): share(span) >= 0.25; share(span) >= 2 x share(haar) and >= 2 x share(rdict); share(amp) >= share(all).
- P-ISO: the matched-norm isotropic perturbation (ISO4/ISO6, 3.2) shows cos(dr, de) within 0.1 of INT4/INT6 (no prior direction; reported either way).
- P-E (controls): share(group K64) - mean share(norm-matched-64) <= 0.01 (language features carry damage in proportion to their share of the perturbation); share(group) > share(random-64).
- P-BOS: share(bos_only) < 0.05 and share(full_bos) - share(full) <= 0.05.
- P-LAYER (descriptive): share(full_L6) < share(full_L12) < share(full_L18).
- P-FLOOR: |share(ulp_jitter)| <= 0.01 (bf16 rounding of partial edits is negligible).

**Decision rules (CI = the CI named in 2.5/2.4).**
- B-confirm: the two-stage CI upper bound of macro median cos(dr, de) is < -0.3 at INT4 AND < -0.5 at INT6.
- B-falsify: the CI of macro median cos lies inside [-0.1, 0.1] at both INT4 and INT6.
- B-partial: anything else (report the point values; wording "partial anti-alignment").
- C-span-strong: share(span) lower CI bound >= 0.25 AND span - haar and span - rdict contrasts both have p_Holm < 0.05 with ratio >= 2.
- C-span-weak: share(span) upper CI bound <= 0.15.
- Holm family H-Q1 (7 contrasts, sentence-position bootstrap p): span - all, span - haar0, span - rdict, amp - all, group - normmatched(mean of 3), group - random64(mean of 3), group - actmatched(mean of 3).

**Outcome table (how the paper wording changes):**

| B | C | ISO | paper wording |
|---|---|---|---|
| confirm | span-strong | ISO differs (INT more negative by >= 0.1, CI) | central claim: "JumpReLU codes overreact to GPTQ's perturbation and the error term cancels them; the damage lies in the active dictionary span but the code misrepresents it" |
| confirm | span-strong | ISO similar | same, but "a property of the SAE under any small perturbation of this size, not specific to GPTQ" |
| confirm | span-weak | any | "codes and error cancel, and the restorable damage lies mostly outside the active dictionary span" (dark-matter reading; scope the sentence to "the active dictionary span", not "the error term") |
| partial | any | any | report numbers; keep the current corrected sentence ("non-additive across feature code and error term"); no mechanism claim |
| falsify | any | any | "non-additivity arises downstream of layer 12, not from cancellation inside the SAE split"; Q1 is not the central question; fall back to the current C2 wording |

E outcomes: group - normmatched with CI excluding 0 and >= 0.01: "language features carry more damage than equally large non-language restorations"; CI including 0: "language features carry damage in proportion to their share of the perturbation, no more" (expected); group <= random-64: say so plainly.

Null handling: a null in C or E is reported as a null with its CI; the corresponding sentence in the paper is weakened, never the number.

### 3.2 (b) Procedure, experiment B (per-token geometry; lower stack only)
States compared with FP on the eval set (27 x 300 sentences):
1. **INT4**, **INT6** (GPTQ).
2. **FLOOR**: FP again with another batching (`make_batches(..., batch_size=7, max_tokens=None)`); rows aligned by (language, sentence index, position). Gives the numerical floor of dx in bf16.
3. **ISO4**, **ISO6** (matched-norm isotropic control): x_iso = bf16(x_fp + |dx_t^{INT b}| u_t), u_t uniform on the unit sphere (seeded per token), so the perturbation has the same per-token norm as the quantized one but a random direction. Geometry computed exactly as for a state.

Per pair, compute every quantity of 2.5 per token, and per sentence: sum err^2, sum x^2, L0, n tokens, mean |x| (per-sentence fidelity, FP, INT4, INT6). Flip counts per feature per language (int32 [27, 16384] for F+ and F-).

Cost: lower-only passes, about 2 min per state; total about 15 min including ISO.

### 3.3 (b) Procedure, experiment C (restoration variants, INT4; INT6 raw optional)
Recipient = INT4 model on the eval batches; donor = FP cache (L12 rows, BOS rows, L6 and L18 rows). Every configuration below adds a per-token vector delta_t to the recipient's valid rows (x' = bf16(float32(x_q) + delta_t)) unless stated, then runs `upper` and reads per-sentence NLL. Global configurations run on all 27 languages.

| name | delta_t | note |
|---|---|---|
| `all` | dr | = old `rescue_all` (kind `donor`, all features); run through `fi.apply_edit` for bit-identity |
| `error` | de | = old `rescue_error` (kind `donor_error`) |
| `full` | dx | = old `rescue_full` (kind `donor_resid`, exact bf16 donor rows) |
| `amp` | dr_amp | amplitude changes only |
| `flip` | dr_flip | on/off flips only |
| `flip_on` | dr_on | features quantization switched off, restored |
| `flip_off` | dr_off | features quantization switched on, removed |
| `span` | P_S dx | P_S = Q Q^T, Q = orthonormal basis of span{d_f : f in S_t} (QR of the stacked decoder rows, columns with \|R_jj\| < 1e-6 max\|R\| dropped; k_t = numerical rank); note P_S dx = dr + P_S de |
| `cospan` | dx - P_S dx | the complement; span + cospan = full (interaction reported) |
| `haar0`, `haar1` | Q_R Q_R^T dx, Q_R = QR of a seeded Gaussian [2304 x k_t] | rank-matched isotropic random subspace |
| `rdict` | projection of dx onto the span of k_t decoder rows drawn uniformly (seeded) from features with a_fp = a_q = 0 at t | rank-matched random dictionary subspace (decoder rows are not isotropic) |
| `ulp_jitter` | x' = bf16(x_q + s * ulp_bf16(x_q)), s in {-1, 0, +1} uniform per coordinate (seeded) | bf16 rounding floor of partial edits |
| `bos_only` | BOS row replaced by the FP BOS row; content rows unchanged | measures the BOS choice |
| `full_bos` | `full` plus the FP BOS row | |
| `full_L6`, `full_L18` | whole-residual patch (content rows) at `blocks.6/18.hook_resid_post` with the matching lower/upper split | depth points |

Projection arithmetic: float32, chunks of at most 128 tokens (memory: 128 x 2304 x 192 x 4 B = 0.23 GB), k_t typically 100-200 (L0 about 80 per state).

Per configuration and language the engine also sums: |delta|^2, |dx - delta|^2, |dx|^2 (energy captured = sum |delta|^2 / sum |dx|^2), and the `apply_edit`-style `sum_norm_ratio`, `rows`.

Optional stage C6 (only if the remaining Slurm time covers 1.1 x the INT4 stage, via `phase1_func_run.next_precision_fits`): INT6 with configs `all, error, full, amp, flip, span, haar0`; raw rec_l in nats/token only (descriptive).

### 3.4 (b) Procedure, experiment E (restoration controls, INT4, per-language configs on the language's own text)
- `group` = `rescue_K64@l` (kind `donor`, K64 group): bridge to the old 2.0 %.
- `act0..2` = old `rescuectrl0..2_K64@l` (activity-matched draws 0-2 of the manifest): bridge to the old 1.1 %.
- `rand64_0..2`: 64 features drawn uniformly without replacement from the supported non-selective pool (`phase1_func_groups.pool_ids(dev_view(sel))`), seed `seed_for(0, code, r)`.
- `nm64_0..2` (norm-matched): selection on the **dev** set F (no eval data): for language l and feature f, m_{l,f} = mean over dev tokens of ((a_fp - a_q)_f)^2 |d_f|^2 at INT4 (lower-only passes FP and INT4 on F). For each group member g (in descending m_{l,g}), choose uniformly among the 3 nearest still-available pool features in |log m_{l,f} - log m_{l,g}| (same greedy scheme as `draw_controls`, M = 3, seed `seed_for(0, code, 64, r)`); members with m = 0 matched to pool features with m = 0 at random. Written to `controls_q1.json` (with sha256, and the achieved match: group vs control sum of m) BEFORE stage C starts.
- Achieved norm match on eval is reported from the stats (`sum_norm_ratio / rows`) for group vs nm64.

Cost J1: C = 17 global configs (table in 3.3) x 4.6 min ≈ 1.3 h; E = 10 per-language configs x 27 x 10 s ≈ 45 min; B ≈ 15 min; donor caches ≈ 5 min; two artifact builds ≈ 38 min; optional C6 ≈ 35 min. Total ≈ 3.3 h (+0.6 h optional). Request `-t 06:00:00`.

### 3.5 (b) Procedure, FVU per language (CPU)
- **Cross-language (exploratory, partly seen):** per language, outcome I_l = share_l(full) - share_l(all) - share_l(error) (and the three shares separately) against FVU_l (FP), tokens per sentence T_l (mean `ntok`), rms norm N_l (from `fidelity.csv` and the item files). Report Spearman rho with language-cluster CIs, the predictor correlation matrix and VIFs; partial Spearman (rank residuals) only if every VIF < 10, otherwise state "not identifiable across languages". This part runs NOW on the existing GPTQ rescue files and is labelled "exploratory, the rho = 0.93 was seen before".
- **Within-language (pre-registered, needs J1):** per sentence i of language l: y_i = [g_full(i) - g_all(i) - g_err(i)] / N_i with g_c(i) = L^q_none(i) - L^q_c(i) (nats per token, not a fraction: per-sentence gaps are too noisy to divide by); predictors FVU_i (FP, sum err^2 / sum x^2 over the sentence's valid tokens), log N_i, mean |x|_i, all z-scored within language. Model: OLS of y on the three predictors with language fixed effects (z-scoring within language removes language means). CI: sentence-id cluster bootstrap (resample the 300 ids, same ids in all languages), B = 2000, seed 4.
- **Decision:** "SAE reconstruction quality drives the non-additivity" only if beta_FVU > 0 with CI excluding 0 both alone and with log N and |x| in the model. Otherwise: "FVU, fertility and norm are collinear across languages and the within-language test does not separate them" (expected wording if null). Also report the within-language correlations of FVU_i with N_i and |x|_i (if they are also >= 0.9, the test is uninformative and is reported as such).

### 3.6 (c) Confound checklist, Q1

| # | confound | concrete sanity test |
|---|---|---|
| 1 | wrong hook point (SAE layer vs split point) | G-HOOK; G-FVU equals the old per-language FVU |
| 2 | BOS row in statistics (massive activation dominates norms) | unit test `test_geometry_ignores_bos_and_padding` (BOS/padding rows set to 1e6 or NaN do not change any statistic); report the count of rows per language equals `fidelity.csv` rows |
| 3 | BOS never restored biases "41 %" downward | configs `bos_only`, `full_bos` |
| 4 | JumpReLU threshold handling (a value in (0, theta) or a different threshold vector) | G-THR; unit test `test_flip_sets_use_exact_zero` |
| 5 | dtype: bf16 rows vs float32 math; rounding of partial edits | geometry in float32 from bf16 values (G-ID: max \|dx - dr - de\| / \|dx\| < 1e-4); `ulp_jitter` floor config; `full` uses exact donor rows |
| 6 | FP and quantized passes mixed up (donor built in the wrong state) | G-STATE, G-DONOR; `full` must recover > 0 at INT4 (else abort) |
| 7 | batching differs from the old jobs (numerical drift) | G-BRIDGE (bitwise per-sentence NLL) |
| 8 | artifact differs from the old one | G-ART, G-ART6 |
| 9 | tiny dx makes any flip look like huge anti-alignment (cos -> -1 trivially) | FLOOR state and ISO controls at matched norm; report cos binned by \|dx\|/\|x\| deciles so that the INT4/INT6 comparison is at equal perturbation size |
| 10 | span projection numerically unstable (near-dependent decoder rows) | rank tolerance; unit test against `numpy.linalg.lstsq`; report the distribution of k_t and the share of dropped columns |
| 11 | random-subspace control not rank-matched or not seeded | unit tests on rank and determinism; two Haar draws + one dictionary draw |
| 12 | norm-matched controls selected on eval data (leakage) | selection uses dev ids F only; G-DISJ; `controls_q1.json` written before stage C (timestamp + sha in meta) |
| 13 | first-token prediction is unrepairable by content patches | stated in every report; `bos_only` quantifies it |
| 14 | token-count / FVU collinearity across languages | within-language analysis (3.5) |
| 15 | INT6 share undefined (gap < 0.02) misreported as a share | analysis code returns `None` for shares when the gap rule fails (unit test `test_min_gap_rule`); INT6 tables show nats/token only |
| 16 | GPU memory (old jobs peaked at 9.46 GB of 11 GB) | projection chunks of 128 tokens; peak GPU logged per stage; smoke job first |
| 17 | sae-lens version changed encode (e.g. input normalisation) | G-FVU; pinned env from `reports/g0/ada_env_freeze_20261015.txt` |

### 3.7 (d) Outputs, Q1
Raw job directory (Ada `/home2/karma/duan-verify/out/phase1/srw-q1/`, fetched to `/home/karma/Documents/ANLP/project/transfer_runs/srw-q1-<jobid>/`, sha256 checked; never in git):
- `meta_q1.json`: args, spec sha256, code sha256s, gates, artifact hashes, per-stage seconds and peak GPU, `complete`, `stages_done`.
- `weights_manifest.json` (wrapper), `gates.json`, `gpu_mem.log`, `wandb/`.
- `geometry_{INT4,INT6,FLOOR,ISO4,ISO6}.pt`: dict of float32 tensors per token: `lang` (int16), `sent` (int16), `pos` (int16), `n_dx, n_dr, n_de, n_x, cos_r_e, cos_r_x, cos_e_x, n_amp, n_flip, n_on, n_off, cos_flip_e, cos_amp_e, phi_flip, phi_amp, phi_cross, cnt_A, cnt_on, cnt_off, l0_fp, l0_q` (+ `margin_*` if OPEN-1 resolves); `flip_counts` int32 [27, 2, 16384].
- `fidelity_sent_{FP,INT4,INT6}.pt`: per (lang, sent): `sum_err2, sum_x2, l0_sum, n, sum_xnorm`.
- `controls_q1.json`: rand64 and nm64 sets per language, the dev statistic used, achieved match, sha256.
- `restore_INT4_{bounds,codes,span,random,floor,bos,layers,controls}.pt` and optional `restore_INT6_*.pt`: each in the `func_lm_eval` format (`precision`, `split`, `ids`, `languages`, `items {"code|name": {"nll", "ntok"}}`, `stats {"code|name": {...sums}}`) so that `phase1_func_analysis.Run` loads it; the `none` items are in `restore_INT4_bounds.pt`, the FP `none` in `restore_FP_none.pt`.
Analysis outputs (repo, untracked): `out/srw/q1_geometry/`, `out/srw/q1_restoration/`, `out/srw/q1_fvu/`, each with `report.md` (verdict against 3.1 first, then tables, then "what these CIs do not cover": one GPTQ seed, one SAE, one layer for the SAE split, FLORES only, 300 sentences, languages fixed in the sentence-level CI), plus CSVs: `geometry_by_language.csv`, `geometry_macro.csv`, `geometry_by_dx_decile.csv`, `flips_by_language.csv`; `restoration_by_language.csv` (precision, language, gap, config, rec, rec_lo, rec_hi, share, share_lo, share_hi, energy_captured), `restoration_macro.csv`, `contrasts.csv` (with Holm), `bridge_check.csv`; `cross_language.csv`, `within_language.csv`.

### 3.8 (e) Unit tests to write first (CPU, tiny synthetic tensors; ToyModel/ToySAE with d = 8, F = 32)
`scripts/g0/tests/test_srw_q1_geometry.py`:
- `test_identity_dx_equals_dr_plus_de` (random rows, max error < 1e-5).
- `test_amp_plus_flip_equals_dr` and `test_flip_on_plus_off_equals_flip`.
- `test_flip_sets_use_exact_zero` (a feature at exactly theta counts as active; 0 as inactive; no epsilon).
- `test_cos_and_shares_match_bruteforce` (per-token loop in float64 vs vectorised float32, tol 1e-5; shares sum to 1).
- `test_geometry_ignores_bos_and_padding` (BOS and padding rows set to 1e6/NaN, outputs unchanged).
- `test_pooled_cos_vs_median` (constructed example where they differ; both returned).
- `test_alignment_by_sentence_and_position` (two batchings of the same sentences give identical per-token keys and rows).
- `test_iso_perturbation_norm_matched_and_seeded`.
`scripts/g0/tests/test_srw_q1_deltas.py`:
- `test_span_projection_matches_lstsq` (vs numpy least squares per row).
- `test_span_projection_idempotent_and_contains_dr` (P_S dr = dr; P_S dx - dr = P_S de).
- `test_span_plus_cospan_equals_dx`.
- `test_rank_tolerance_drops_dependent_rows` (duplicate decoder row -> rank k-1).
- `test_haar_subspace_rank_matched_orthonormal_seeded` (Q^T Q = I, rank = k_t, same seed same Q, other seed other Q).
- `test_rdict_draws_only_inactive_features`.
- `test_ulp_jitter_moves_at_most_one_bf16_step`.
- `test_all_error_full_bitwise_equal_old_kinds` (new engine's `all`, `error`, `full` on the toy equal `fr.evaluate_precision` with `donor`, `donor_error`, `donor_resid` bitwise).
- `test_bos_configs_touch_only_position_zero`.
- `test_layer_split_configs_use_matching_donor_layer` (toy with two split points; donor at the wrong layer raises).
`scripts/g0/tests/test_srw_q1_controls.py`:
- `test_rand64_from_pool_disjoint_from_group_seeded`.
- `test_normmatched_greedy_matching_and_size` (64 distinct pool features, none in the group, match error smaller than random on a planted example).
- `test_selection_uses_only_fit_ids` (passing eval ids raises).
`scripts/g0/tests/test_srw_q1_analysis.py`:
- `test_share_reproduces_phase1_func_analysis` (synthetic Run objects: new `gap_stats.share_table` equals `rescue_effect` fractions and macro bitwise).
- `test_min_gap_rule` (gap lower bound <= 0.02 -> share None).
- `test_language_cluster_ci_and_contrast_pairing`.
- `test_decision_rules_q1` (synthetic medians/CIs map to confirm/partial/falsify and to the outcome-table row).
- `test_bridge_check_flags_mismatch`.
`scripts/g0/tests/test_srw_q1_fvu.py`:
- `test_within_language_slope_recovers_planted_effect` and `test_language_fixed_effects_remove_between_language_confound` (planted between-language collinearity with zero within-language slope -> slope CI covers 0).
- `test_vif_flag`.
`scripts/g0/tests/test_srw_q1_run.py`:
- `test_entry_uses_patched_build_namespace` (monkeypatch `their_code.build_namespace` with a sentinel; the runner's setup must call it).
- `test_stage_resume_skips_done_stages_and_refuses_changed_fingerprint`.
- `test_toy_end_to_end` (runner core with injected toy callables writes all files; `full` on the toy equals FP NLL when the donor is the toy FP and the split is at the top).

### 3.9 (f) Ada job J1 (`srw-q1`)
- Entry: `srw.q1_run:main` through the wrapper. Command (on Ada, `cd /home2/karma/duan-verify`, `SNAP=/home2/karma/duan-verify/phase1/repo_<name>`):
  `sbatch -A nlp --exclude=gnode068,gnode069,gnode076 -t 06:00:00 --export=ALL,REPO=$SNAP,FROZEN=1,RECORD=1,WANDB_MODE=offline,G0_WANDB=1 $SNAP/scripts/g0/run_gptq.sbatch srw-q1 wrap --entry srw.q1_run:main --weights gptq -- --out {OUT} --flores-root {BASE}/phase1/data --selectivity {BASE}/out/phase1/p1-mask/eq/selectivity.pt --manifest {REPO}/reports/functional_validation/groups_manifest.json --thresholds {REPO}/reports/phase1/sae_thresholds.csv --fidelity-ref {REPO}/out/srw/q1_ref/fidelity.csv --commit {COMMIT} --precisions FP 4 6 --stages B E C --optional-int6-restore`
  (`--fidelity-ref`: a copy of `analysis_gptq_rescue/fidelity.csv` placed in the snapshot for G-FVU.)
- Smoke first: same with `--languages eng_Latn hin_Deva khm_Khmr --max-sentences 20 -t 01:30:00` (artifact builds dominate); G-FVU and G-BRIDGE then run on the subset (the old files hold all 300 ids; compare the matching ids).
- Stage order: setup + gates -> donor caches FP (L6, L12 with BOS rows, L18; eval) -> B (FLOOR, ISO, INT6 geometry, INT4 geometry; dev FP/INT4 statistic for nm64) -> write `controls_q1.json` -> C+E at INT4 (families saved one file each) -> optional C6 -> `restore()`, meta complete.
- Resources: 1 x 2080 Ti, 6 CPUs, 40 GB RAM (host: two artifacts about 4 GB each + original state about 5.2 GB + donor caches about 2 GB per layer x 3 ≈ 19 GB). Peak GPU target <= 10 GB.
- Resume/idempotency: `common.StageStore` writes each stage's file via temp file + rename and a `stages_done` entry with a fingerprint (sha256 of args, spec, code, artifact hashes); a restart skips matching stages and refuses a directory whose fingerprint differs (new `--out` needed). Donor caches are not persisted (recomputed in about 5 min). `weights_manifest.json` refuses another weight set.
- wandb: `G0Logger.start(project=<the project's existing wandb project, reports/wandb_schema_v2.md>, name="srw-q1-<SLURM_JOB_ID>", config={args, spec_sha256, artifact hashes, code hashes}, out_dir=OUT)`; log gates, per-stage seconds, peak GPU, and the bridge macro shares; offline on the compute node, `wandb sync` from the login node afterwards with the key from the Ada `.env` (never echoed).
- Validation after the job: `sacct` COMPLETED 0:0, `GPU 0:` line, no `CUDA initialization` warning, meta complete, all gates true, files present, sha256 after `scp`, G-ART6 hash.

### 3.10 (g) CPU-only parts, Q1
- Now (no new data): cross-language FVU table (3.5) from `analysis_gptq_rescue/{fidelity,rescue}.csv` and `gptq_rescue/func_lm_eval_INT4.pt`; per-sentence interaction from existing items (the 67-100 % figure, with sentence-id CIs); bridge-check code tested on the old files (it must reproduce 0.108/-0.044/0.414 exactly from the old files).
- After J1: all analyses of 3.7 (geometry aggregation, restoration shares, contrasts, within-language FVU).

---

## 4. Question 2: is the restorable damage language-specific and low-rank, but not aligned with the language features?

### 4.1 (a) Question, predictions, decision rules (pre-stated)

**Question.** Can a correction of the INT4 layer-12 residual that is fitted on FLORES dev (no FP model at test time) recover a language-dependent share of the INT4 loss gap on held-out FLORES devtest, and does the damage subspace coincide with the language's K64 decoder span?

**Predictions (E3 proposal and the open-questions note, adopted unchanged):** share(mean_global) 0.02-0.05; share(mean_lang) >= share(mean_global); share(rrr_global_k8) 0.10-0.20, share(rrr_lang_k8) 0.15-0.30; share(rrr_lang_k2) 0.10-0.20 and at least 0.03 above share(rrr_global_k2); share(k64span) <= 0.05 and not above the control spans.

**Primary contrasts (Holm family H-Q2, sentence-position bootstrap):**
- C2.1 language-conditional: d1 = share(rrr_lang_k2) - share(rrr_global_k2). Supported if d1 >= 0.03 and its CI lower bound > 0.
- C2.2 low-rank (localization, oracle): d2 = share(oracle_lang_k8) - 0.5 x share(full). Supported if the CI lower bound of d2 > 0 (rank 8 per language recovers at least half of what the whole residual recovers).
- C2.3 alignment with language features: d3 = share(k64span) - mean_r share(ctrlspan_r). "Aligned" if d3 >= 0.03 and CI lower bound > 0; "not aligned" if the CI upper bound < 0.03; else "inconclusive".

Decision rule (decided 2026-12-08, before any data): "supported" (C2.1, C2.2) and "aligned" (C2.3) require the CI rule AND rejection in the Holm family H-Q2; "not aligned" (upper bound < 0.03) and "inconclusive" stay CI-based.

**Outcome -> wording:**
- C2.1 and C2.2 supported, C2.3 not aligned: "the restorable 4-bit damage at layer 12 is language-specific and low-rank, but not in the language features" (sharpest C2; NAACL figure).
- C2.1 not supported: "no language-conditional low-rank structure at layer 12 beyond a global correction" (LCD's per-language picture does not transfer to activation-level correction at one layer of Gemma-2-2B GPTQ INT4; say that the setting differs: activations vs weights, one layer vs all, 4 vs 3 bits).
- C2.2 not supported: "the restorable damage is high-dimensional and token-specific" (dense corrections stay far below the whole-residual patch).
- C2.3 aligned: contradicts the current title "Do Not Carry Its Damage"; the title and C2 must change (flag to the user immediately).
- Predictive (`rrr_*`, `mean_*`) results are deployable repairs; oracle (`oracle_*`, `k64span`, `ctrlspan`, `randsub`) results need the FP residual at test time and are localization measures only. The report keeps the two apart.

### 4.2 (b) Procedure, Q2 (GPTQ INT4 only; INT6 has no defined share)
**Fit pass (FLORES dev ids F, 300 per language, lower stack only):** FP and INT4 layer-12 rows of valid tokens, z = x_q, y = dx = x_fp - x_q, kept on the host as bf16 (about 27 x 300 x 50 tokens x 2304 x 2 arrays x 2 B ≈ 3.7 GB; OPEN-6 for the exact token count). Fold assignment: `fold(id) = int(sha256(f"q2:{id}"), 16) % 5` (sentence-level, the same in every language, so no sentence is split across folds and translations stay together).

**Fitted objects (float64 statistics from the bf16 rows, `srw/q2_fit.py`, run inside the job on the CPU):**
- per language l: m_l = mean z, mu_l = mean y, C_zz,l, C_yz,l (centred, per token), S_l = mean y y^T (uncentred).
- global: language-balanced averages (each language's per-token statistics averaged over languages with weight 1/27; avoids fertility weighting).
- `mean_global`: delta = mu_g; `mean_lang`: delta = mu_l.
- ridge: B = C_yz (C_zz + lambda I)^-1, lambda = c x tr(C_zz)/d, c in {1e-3, 1e-2, 1e-1, 1, 10, 100}, chosen per model (global and each language) by 5-fold CV on dev minimising held-out sum |y_c - B z_c|^2 (never on loss, never on devtest).
- reduced-rank ridge (RRR) rank k in {1, 2, 8, 64}: U_k = top-k eigenvectors of B C_zz B^T; delta_t = mu + U_k (W_k (z_t - m)) with W_k = U_k^T B (stored as U_k [d x k], W_k [k x d]); `rrr_global_k*`, `rrr_lang_k*`; also `ridge_global`, `ridge_lang` (full rank).
- oracle subspaces: V_k = top-k eigenvectors of S (global or per language), k in {1, 2, 8, 64}; delta_t = V_k V_k^T dx_t (needs the FP donor on devtest).
- `k64span`: delta_t = Q Q^T dx_t, Q = orthonormal basis of the language's 64 K64 decoder rows; `ctrlspan0..2`: the same for activity-matched control draws 0-2 (manifest); `randsub_k{2,8,64}`: seeded Haar subspace of rank k (global, fixed across tokens).
- in-job references: `full` (bridge 0.414), `group` (`rescue_K64@l`, bridge 0.020).

**Evaluation (devtest ids E, INT4 recipient, FP donor):** configurations as listed: 2 mean + 8 RRR + 2 full-rank ridge + 8 oracle + 1 K64 span + 3 control spans + 3 random subspaces + `full` + `group` = 29 passes per language x 27 languages x 10 s ≈ 2.2 h. Per config and language the engine also sums |delta|^2, |dx - delta|^2, |dx|^2 (held-out activation-space R^2 = 1 - sum|dx - delta|^2 / sum|dx|^2).

**CPU after the job:** principal-angle overlap ov(A, B) = |U_A^T U_B|_F^2 / min(k_A, k_B) between V_8^l and the K64 span vs the control spans (random-subspace expectation 64/2304 ≈ 0.028); per-language shares; contrasts; CV curves.

### 4.3 (c) Confound checklist, Q2

| # | confound | sanity test |
|---|---|---|
| 1 | fit/eval leakage | dev ids for fitting, devtest ids for evaluation; G-DISJ; lambda chosen by CV on dev only; unit test `test_fit_refuses_eval_ids` |
| 2 | CV folds split a sentence or its translations | sentence-id folds shared by all languages (unit test) |
| 3 | token-count weighting makes the global fit an English/low-fertility fit (or the reverse) | language-balanced global statistics (unit test with two languages of unequal size) |
| 4 | overfitting at rank 64 / full rank | held-out R^2 and held-out share; a rank-64 predictive fit that is worse than rank 8 is reported as such |
| 5 | oracle vs deployable mixed up in the text | separate tables; config names carry `oracle_`/`rrr_` prefixes |
| 6 | K64 span compared with a span of a different rank | control spans have the same size (64) and the same pool rules; randsub at k = 64 as an isotropic reference |
| 7 | numeric ill-conditioning of C_zz in float32 | statistics in float64; eigen-solves in float64; unit test with a near-singular C_zz |
| 8 | bf16 rounding of small corrections (mean shifts are small) | `ulp_jitter` value from J1 used as the floor; corrections whose share is within the floor are called "no measurable effect" |
| 9 | the INT4 recipient or the FP donor in the wrong state | G-STATE, G-DONOR, G-BRIDGE (as Q1) |
| 10 | BOS | fit and evaluation on valid (non-BOS) rows only; BOS left quantized |

### 4.4 (d) Outputs, Q2
Raw (`transfer_runs/srw-q2-<jobid>/`): `meta_q2.json`, `weights_manifest.json`, `gates.json`, `fits/q2_fits.pt` (m, mu, U_k, W_k, V_k, chosen lambda per model, CV errors; about 30 MB), `fit_diagnostics.json`, `restore_INT4_q2_{bounds,mean,rrr,oracle,spans}.pt` (`func_lm_eval` format), `restore_FP_none.pt`.
Analysis (`out/srw/q2_lowrank/`): `report.md`, `restoration_macro.csv`, `restoration_by_language.csv`, `contrasts.csv` (H-Q2 with Holm), `principal_angles.csv`, `fit_cv.csv`, `heldout_r2.csv`.

### 4.5 (e) Unit tests first (`scripts/g0/tests/test_srw_q2_fit.py`, `test_srw_q2_analysis.py`, `test_srw_q2_run.py`)
- `test_mean_shift_language_balanced`.
- `test_rrr_recovers_planted_rank2_map` (y = B z with rank-2 B plus noise: rank 2 recovers it, rank 1 does not, rank 8 no better than 2 on held-out data).
- `test_cv_selects_lambda_on_fit_folds_only` and `test_folds_by_sentence_id_shared_across_languages`.
- `test_fit_refuses_eval_ids`.
- `test_oracle_subspace_top_eigvecs` (planted dominant direction).
- `test_fixed_subspace_delta_is_projection` (idempotent, applied to valid rows only).
- `test_affine_delta_applies_only_valid_rows_and_dtype_roundtrip`.
- `test_principal_angle_overlap_bounds` (identical -> 1, orthogonal -> 0, random -> about k/d).
- `test_decision_rules_q2` (synthetic shares -> the four outcome rows).
- `test_entry_uses_patched_build_namespace`, `test_toy_end_to_end_q2`.

### 4.6 (f) Ada job J2 (`srw-q2`)
- `sbatch ... -t 05:00:00 ... run_gptq.sbatch srw-q2 wrap --entry srw.q2_run:main --weights gptq -- --out {OUT} --flores-root {BASE}/phase1/data --selectivity ... --manifest ... --commit {COMMIT} --precisions FP 4 --fit-n 300 --ranks 1 2 8 64`.
- Stages: setup + gates -> fit pass (FP, INT4 lower on F; ≈ 5 min) -> CPU fit (≈ 10-20 min, 6 threads) -> save fits -> FP donor cache on E -> eval at INT4 (≈ 2.2 h) -> meta complete. Total ≈ 3.0 h including one artifact build.
- Host RAM ≈ 3.7 GB fit rows + 4 GB artifact + 5.2 GB original + 2 GB donor ≈ 15 GB.
- Resume: as J1; the fit file is a stage (a restart reuses it after its fingerprint matches).
- wandb `srw-q2-<jobid>`: gates, chosen lambdas, held-out R^2 per model, bridge shares.

### 4.7 (g) CPU-only parts, Q2
Principal angles, all statistics, CV diagnostics; the fitting code itself is CPU code (tested locally on synthetic data before the job).

---

## 5. Question 3: why does 4-bit ablation harm drop for eng, por, sun (and pol)? (inside experiment F)

### 5.1 (a) Question, predictions, decision rules (pre-stated)

**Question.** Does ablating a language's K64 group push generation into another (sibling) language, and is the INT4 model already more confused between siblings for the languages whose excess harm drops at INT4 (D3 = eng, por, sun)? Secondary: is loss-based harm a valid importance measure when ablation switches the output language?

**Measures** (per language l, state s in {FP, INT4}, condition c in {none, zero_K64, ctrl0, ctrl1, ctrl2}; 100 prompts):
- N_l^s(c) = share of continuations whose GlotLID top-1 label is not l's label (non-target share);
- Sib_l^s(c) = share labelled as one of l's pre-registered siblings (`prereg/q3_siblings.json`, only for D4 and the comparators listed there);
- ablation-induced switch X_l^s = N_l^s(zero_K64) - mean_r N_l^s(ctrl_r);
- baseline confusion B_l^s = N_l^s(none); its INT4 change dB_l = B_l^INT4 - B_l^FP.

**Predictions (open-questions note, adopted unchanged):**
- P3.1: mean_{D3} X^FP - mean_{U18} X^FP > 0.
- P3.2: mean_{D3} dB - mean_{U18} dB > 0.
- P3.3: Spearman(dE_l from E1, dB_l) over 27 languages <= -0.4.
Holm family H-Q3 = {P3.1, P3.2, P3.3} (P3.1-P3.2 by prompt-id cluster bootstrap, B = 2000, seed 3; P3.3 by language bootstrap).

**Decision:**
- "Fallback supported" if P3.2 holds (Holm) AND at least one of P3.1, P3.3 holds. If it holds for por and sun but eng shows no switch or confusion increase: "fallback may explain por and sun, not eng" (eng has no close sibling: the hypothesis predicts this weakness).
- "Not supported" otherwise: report the pattern as reproducible heterogeneity without a mechanism (appendix or discussion only).
- pol: secondary only (D4 repeats of P3.1/P3.2, descriptive).
**Validity check of loss-based harm (F's main role):** per language, X_l^FP with Holm over 27 languages; the paper says "K64 ablation switches the output language in n/27 languages at FP" (replication of Chou/Deng, cited); the rule from the 12-05 plan stands: "FP effect positive in >= 20/27 languages counts as a behavioural effect". Any language with X_l^FP > 0.2 is flagged in the paper as "its loss-based harm is partly a language-switching effect"; Spearman(X_l^FP, E_l^FP) reported.

### 5.2 (b) Procedure, Q3
- Prompts: from the eval ids E (the sentences of E1); take, in ascending id order, the first 100 ids for which the tokenized sentence has at least 28 content tokens in EVERY language (16 prompt tokens + 12 gold continuation tokens); no fallback (see the decision paragraph below). Prompt = BOS + the first 16 content tokens; equal length in every batch, so there is no padding.

**Decision 2026-12-08, before any Q3 data (OPEN-5 resolved negatively).** With the real gemma-2-2b tokenizer and FLORES devtest, the number of the 300 eval ids having at least N content tokens in EVERY one of the 27 languages is: N=48: 7, N=44: 10, N=40: 19, N=36: 35, N=32: 65, N=30: 84, N=28: 107, N=26: 134, N=24: 161 (binding languages eng, ind, por, zho, jpn). The original rule (48 tokens, fallback 40, 100 prompts) therefore cannot be met and `q3_prompts.py` raised. Decision: keep 16 prompt tokens and 100 prompts; the minimum content length becomes 28 tokens (16 prompt + gold_len 12), so the first 100 ascending ids with >= 28 tokens in every language are used (107 qualify). gold_len = 12: the gold continuation only calibrates the language ID; the generated length is set separately by `--n-new 32`. The 40-token fallback is removed; the new rule is the only rule, and any other fallback would be a post-data choice. Consequence and risk: gold texts are only 12 tokens, so the gold LID accuracy gate (>= 0.9 per language, risk 1 below and `q3_analysis` RULES) may fail for some languages on such short text. The threshold is NOT changed; languages failing it are flagged and the P3 tests repeated without them, as already specified. **LID on the 32 generated tokens is the primary measurement**; the 12-token gold texts are a calibration check only.
- Written once to `prompts_q3.json` by `srw/q3_prompts.py` on the Ada login node (needs the gated tokenizer) and frozen (sha256) before the GPU job.
- Generation: greedy argmax on float32 logits of the last position, 32 new tokens, no KV cache (each step recomputes `lower -> edit -> upper` on the whole sequence, so the edit path is exactly the teacher-forced one); the edit (`fi.apply_edit` kind `ablate`, K64 group or control draw) is applied at every non-BOS position (prompt and generated so far) at every step; `none` = no edit; batch 25 prompts.
- States FP and INT4 (INT6 optional, cheap: `--precisions FP 4 6`). Conditions 5. Languages all 27 (cheap; needed for P3.3 and the validity check).
- Gold continuation: the 12 gold tokens after the prompt (from the tokenized FLORES sentence) are decoded and classified too (LID calibration, no model run).
- LID (CPU, laptop or login node, not in the GPU job): GlotLID v3 (fastText) `predict(text.replace("\n", " "), k=3)`; text = decoded new tokens (`skip_special_tokens=True`), cut at the first EOS. Categories: target, sibling, other same-script, other script, low-confidence (top-1 prob < 0.5), too short (< 10 non-space characters), degenerate (distinct-token ratio of the 32 new tokens < 0.25). N counts everything that is not target; the report also gives N without low-confidence/too-short/degenerate.
- Cost: 27 x 5 x 2 states x 4 batches x 32 steps ≈ 35k forwards of 25 x <= 48 tokens; estimated 30-60 min on the 2080 Ti (OPEN-7: not timed); one artifact build 19 min. Request `-t 02:30:00` (`-t 03:00:00` with INT6).

### 5.3 (c) Confound checklist, Q3

| # | confound | sanity test |
|---|---|---|
| 1 | GlotLID inaccurate on short texts (12-token gold, 32-token generations) or for some languages | gold-continuation accuracy per language; languages with gold accuracy < 0.9 flagged and reported separately; P3 tests repeated without them |
| 2 | GlotLID label names differ from FLORES codes (e.g. Chinese, Malay) | `prereg/q3_glotlid_labels.json` maps every roster code to a label present in `model.get_labels()`; unit test with a stub label list; mapping verified before the job (OPEN-3) |
| 3 | degenerate repetition at INT4 classified as a language | degenerate category; P3 tests with and without it |
| 4 | edit not applied during generation, or applied to BOS | unit test on the toy model (edit at every step, position 0 untouched); in-job gate: `sham` generation equals `none` token for token |
| 5 | FP and INT4 states mixed up | G-STATE; at least one INT4 `none` continuation differs from FP `none` |
| 6 | sibling sets chosen after seeing outputs | `prereg/q3_siblings.json` written now (5.4), sha256 in meta |
| 7 | prompt length differs by language (fertility) | equal token count (16) per prompt; character length reported; tokens-per-character covariate in a sensitivity table |
| 8 | the D3/U18 sets were chosen on the same E1 data that motivate the hypothesis | stated as exploratory; the sets are fixed from `language_level.csv` before the job |
| 9 | teacher-forced loss vs free generation are different behaviours | stated; Spearman(X, E) reported, no causal claim from it |
| 10 | greedy ties / nondeterminism | float32 argmax; rerun of 1 batch at the end of the job must reproduce tokens exactly (gate, warn) |

### 5.4 (d) Pre-registered files (written by WP7 before the job; content fixed here)
`scripts/g0/srw/prereg/q3_siblings.json` (GlotLID-style ISO 639-3 + script labels; final label strings subject to OPEN-3):
- eng_Latn: sco_Latn, nld_Latn, deu_Latn, fry_Latn
- por_Latn: spa_Latn, glg_Latn, cat_Latn, ast_Latn
- sun_Latn: ind_Latn, jav_Latn, zsm_Latn, min_Latn, bjn_Latn
- pol_Latn: ces_Latn, slk_Latn, szl_Latn, csb_Latn
- comparators (for the descriptive sibling table only): spa_Latn: por, glg, cat, ast; ind_Latn: zsm, jav, sun, min; ukr_Cyrl: rus_Cyrl, bel_Cyrl; rus_Cyrl: ukr_Cyrl, bel_Cyrl; zho_Hans: the GlotLID label(s) for traditional Chinese, Cantonese and jpn_Jpan; kor_Hang: none.
`prereg/q3_sets.json`: D3, D4, U18, flat set exactly as in 0.1.

### 5.5 (d) Outputs, Q3
Raw (`transfer_runs/srw-q3-<jobid>/`): `meta_q3.json`, `weights_manifest.json`, `gates.json`, `prompts_q3.json`, `gen_{FP,INT4[,INT6]}.jsonl` (one line per generation: state, lang, cond, prompt_id, prompt_token_ids, gen_token_ids, gen_text).
Analysis (`out/srw/q3_fallback/`): `lid_labels.jsonl` (per generation: top-3 labels and probabilities, category), `gold_calibration.csv`, `switch_by_language.csv` (N, Sib, X, B, dB with CIs per language and state), `contrasts.csv` (H-Q3 with Holm), `report.md`.

### 5.6 (e) Unit tests first (`test_srw_q3_generate.py`, `test_srw_q3_lid.py`, `test_srw_q3_analysis.py`, `test_srw_q3_prompts.py`)
- `test_greedy_generation_matches_bruteforce` (toy model, with and without an edit).
- `test_edit_applied_every_step_never_bos`.
- `test_sham_generation_identical_to_none`.
- `test_prompts_equal_length_and_selection_rule` (ids ascending, the length rule, same ids in every language).
- `test_label_map_covers_roster` (stub label list; a missing label raises).
- `test_categories` (stub LID: target, sibling, same-script, other-script, low-confidence, too-short, degenerate).
- `test_switch_rate_and_excess` (synthetic labels -> N, X, B, dB).
- `test_prompt_cluster_bootstrap_pairs_across_languages_and_states`.
- `test_decision_rules_q3` (synthetic -> supported / partial (eng exception) / not supported).

### 5.7 (f) Ada job J3 (`srw-q3`)
- Prep on the login node: `srw/q3_prompts.py` (tokenizer only, CPU) -> `prompts_q3.json` into the snapshot.
- `sbatch ... -t 02:30:00 ... run_gptq.sbatch srw-q3 wrap --entry srw.q3_run:main --weights gptq -- --out {OUT} --flores-root {BASE}/phase1/data --manifest ... --prompts {REPO}/scripts/g0/srw/prereg/prompts_q3.json --commit {COMMIT} --precisions FP 4 --n-new 32 --batch 25`.
- Resume: one output file per (state, language); a restart skips finished pairs (append-safe jsonl written per language to a temp file, then renamed).
- wandb `srw-q3-<jobid>`: gates, per-state seconds, counts.

### 5.8 (g) CPU-only parts, Q3
LID, gold calibration, all statistics. GlotLID model and fastText stay outside the repo (e.g. `~/.cache/glotlid/`), installed in a separate uv venv (OPEN-4).

---

## 6. Jobs overview and prerequisites

### 6.1 Prerequisites (in order; none started by this spec)
1. Prerequisite A of the parent plan: gemma-2-2b and the L12 SAE in `hf_cache`, env pinned, GPTQ gate job passed with the INT4 hash.
2. Copy `selectivity.pt` (sha256 `2f0422c2c4c4fdeae9024b8afa9c0b68a2baca926f0df5a16aac838e5a0db3f6`) from `~/.cache/anlp-always-late/phase1_runs/p1-mask/eq/` to Ada `/home2/karma/duan-verify/out/phase1/p1-mask/eq/selectivity.pt`; check sha256 on Ada.
3. Copy `analysis_gptq_rescue/fidelity.csv` and the two old item files needed by G-BRIDGE (`legacy_eval/func_lm_eval_FP.pt`, `jobs/gptq-func-rescue-int4/func_lm_eval_INT4.pt`, about 2 MB each) into the snapshot under `out/srw/q1_ref/` (not in git).
4. Deploy a plain copy (tar/rsync) of `scripts/g0`, `third_party/duan2026`, `reports/g0/{their_functions.json,phase1_languages.json}`, `reports/functional_validation/groups_manifest.json`, `reports/gptq_extension/{calibration_freeze.json,artifact_hashes.json}`, `reports/phase1/sae_thresholds.csv`, this spec file, and `out/srw/q1_ref/` to `phase1/repo_srw_<date>` with a `COMMIT` file (`deploy_phase1.sh` refuses uncommitted changes; tell the user).
5. All unit tests pass locally (`pytest scripts/g0/tests/test_srw_*.py`), then one smoke job per runner.

### 6.2 Jobs

| job | entry | states | stages | wall (estimate) | `-t` |
|---|---|---|---|---|---|
| J1 `srw-q1` | `srw.q1_run:main` | FP, GPTQ INT4, INT6 | gates, donor caches, B, E-selection, C+E at INT4, optional C6 | 3.3 h (+0.6 h) | 06:00:00 |
| J2 `srw-q2` | `srw.q2_run:main` | FP, GPTQ INT4 | gates, fit pass, CPU fit, eval | 3.2 h | 05:00:00 |
| J3 `srw-q3` | `srw.q3_run:main` | FP, GPTQ INT4 (INT6 optional) | gates, generation | 1-1.5 h | 02:30:00 |

At most two jobs run at once: queue J1 and J2 first (they share nothing on disk), J3 after. Each job builds its own artifacts (hash-checked, deterministic); building once and saving to disk is not possible on the /home2 quota. Total ≈ 8 GPU-h plus smoke jobs (about 1.5 GPU-h).

---

## 7. Open questions (unverified; must be resolved by the implementer and logged in `progress.md`)

1. **OPEN-1** sae-lens API in the pinned env: is there `hook_sae_acts_pre` (or another way to get JumpReLU pre-activations), and where is the hook name stored (`cfg.hook_name` vs `cfg.metadata.hook_name`)? Pre-activation margins are optional; G-HOOK and G-FVU do not depend on this.
2. **OPEN-2** Do Ada compute nodes have internet for wandb? Default: `WANDB_MODE=offline` in the job, `wandb sync` from the login node.
3. **OPEN-3** GlotLID label names for the 27 roster languages and the sibling labels (Chinese and Malay in particular); verify with `model.get_labels()` before freezing `prereg/q3_glotlid_labels.json`.
4. **OPEN-4** fastText wheel compatibility with numpy 2 (a known `copy=False` failure in some versions); use a separate venv with `numpy<2` if needed. GlotLID model size and download location (outside the repo).
5. **OPEN-5** RESOLVED 2026-12-08: only 7 (N=48) / 19 (N=40) of 300 ids qualify; rule changed to >= 28 tokens (107 ids), see the decision paragraph in 5.2 (b).
6. **OPEN-6** Exact dev token counts per language (memory estimate of the Q2 fit rows assumes about 50 tokens per sentence).
7. **OPEN-7** Generation throughput without a KV cache on the 2080 Ti (estimate 30-60 min) and peak GPU of 25 x 48 x 256000 bf16 logits (about 0.6 GB); time it in the smoke job.
8. **OPEN-8** Whether bitwise reproduction of the old per-sentence NLL (G-BRIDGE) holds on the rebuilt env and other GPU nodes; if not, the job's own FP/INT4 `none` are used and the old numbers are re-derived in-job (the `all/error/full` configs are in every job for this reason).
9. **OPEN-9** Layers 6 and 18: only whole-residual restoration is specified; per-token geometry there needs the Gemma Scope L6/L18 SAEs, which are not on Ada (NAACL extra, not in J1).
10. **OPEN-10** NOISE4 (matched-L2 Gaussian weight noise) does not exist in code; prediction P5 (cancellation also under weight noise) waits for experiment D. The ISO activation-space control in B is NOT a substitute for it and must not be described as one.
11. **OPEN-11** String-level dev/devtest disjointness (G-DISJ) is expected by FLORES design but unverified for these 27 languages.
12. **OPEN-12** The wandb project name to use: take it from `reports/wandb_schema_v2.md` (not copied here).

**Spec corrections reported by the implementers (added 2026-12-07 by the code review, before any job started; see `reports/srw_code_review_q1q2q3_part1.md`):**

13. **CORR-1 (G-FVU on subsets)** G-FVU compares per-language FVU summed over all 300 eval sentences with `fidelity.csv`; it cannot be reproduced on a SENTENCE subset (`--max-sentences`), so it is skipped there (recorded as `ok: null`, "skipped", and stated in the report). Section 3.9's "G-FVU and G-BRIDGE then run on the subset" therefore does not hold for `--max-sentences` smoke runs. A LANGUAGE subset with all 300 sentences can and must run G-FVU for its languages and the per-sentence bitwise part of G-BRIDGE (batches are single-language, so a language's batches do not depend on the other languages); only the 27-language macro targets 0.108 / -0.044 / 0.414 need all languages. (`q2_run` implements this; `q1_run` compares the per-sentence `none` NLL on any subset (soft) but still skips G-FVU on a language-only subset: open item for WP4.)
14. **CORR-2 (whole-residual restoration keeps the upper blocks quantized)** `full` (and `full_L6`, `full_L18`, `full_bos`) replace the residual at the split layer only; every block above the split stays GPTQ INT4. `full` at layer 12 therefore never reaches the FP loss: share(full) = 0.414 measures what the layer-12 state carries, and the remainder of the gap is damage added by blocks 13-25. Likewise share(full_L18) > share(full_L12) > share(full_L6) is expected mechanically (fewer quantized blocks after the split), so P-LAYER is descriptive and must not be worded as "damage localizes in late layers". Only with the BOS row restored AND a split above the last quantized block would `full` equal the FP loss (the toy test `test_full_with_the_bos_row_equals_the_fp_loss_when_only_the_lower_stack_is_quantized`).
15. **CORR-3 (ids and language indices under `--languages`)** With a language subset, batch `lang` and every engine/output index refer to the position of the code WITHIN THE RUN (codes kept in roster order), the output files' `languages` lists the run's codes only and `ids` maps each run code to the same eval (or fit) ids; the selectivity rows (`rates`, `mean_activation`) and the groups manifest are always looked up by ROSTER index / code (`names.index(code)`), never by the run index. Seeds that include the language index (`seed_for(base, lang, batch, name)`: haar, rdict, ulp_jitter; the ISO directions via `(lang, sent)`) therefore differ between a subset run and the full run; smoke-run random-control values are not comparable to the full job's.

---

## 8. Implementation task list (dependency order; separate files per package, no collisions)

Model routing (instructions.md): Sonnet for WP0-WP8 code, tests and Ada work; Haiku for queue/log checks; Opus only for the analysis verdicts in the reports. Every package: tests first (fail), implement, tests pass, no edits to pinned files (section 0.1), no commits.

**WP0 shared utilities (first; blocks WP4, WP6-run, WP7-run)**
- Files: `scripts/g0/srw/common.py` (`seed_for`, `spec_sha256`, `code_sha256s`, `StageStore` (atomic save, fingerprint, resume), `load_stack(args)` that mirrors `phase1_func_run.main`'s setup through `tc.build_namespace` and returns model, sae, `lower_at(L)`, `upper_at(L)`, encode, decode, W_dec, tok, restore, quantize; `eval_data(...)`/`fit_data(...)` building the exact batches of 2.2; all gates of 2.7), `scripts/g0/srw/restore_engine.py` (`LayerDonorCache` with content rows per layer and BOS rows; `evaluate_deltas(lower, upper, encode, W_dec, batches, n_sent, configs, donors, readout)` where a config is either an `fi.apply_edit` kind or a `delta_fn(ctx) -> rows`; row masks for content/BOS; extra energy sums; output in the `func_lm_eval` dict format), `scripts/g0/srw/gap_stats.py` (share table identical to `phase1_func_analysis.rescue_effect`, macro, language-cluster CI, paired contrasts, Holm via `e1_amplification`), `scripts/g0/tests/srw_toy.py` (ToyModel, QuantizedToy, ToySAE copies with a two-split-point variant; not collected by pytest).
- Tests: `test_srw_common.py`, `test_srw_restore_engine.py`, `test_srw_gap_stats.py` (incl. `test_share_reproduces_phase1_func_analysis` on synthetic data AND, marked `skipUnless` the local file exists, on the real `analysis_gptq_rescue` inputs reproducing 0.108 / -0.044 / 0.414).

**WP1 Q1-B geometry (parallel with WP2, WP3 after WP0's toy helper; pure functions)**
- Files: `scripts/g0/srw/q1_geometry.py` (per-token quantities of 2.5, alignment by key, ISO perturbation, aggregation and two-stage bootstrap), test `test_srw_q1_geometry.py`.

**WP2 Q1-C deltas (parallel)**
- Files: `scripts/g0/srw/q1_deltas.py` (`delta_codes(mask kind)`, `delta_span`, `delta_cospan`, `delta_haar`, `delta_rdict`, `ulp_jitter_rows`, BOS row helpers), test `test_srw_q1_deltas.py`.

**WP3 Q1-E controls (parallel)**
- Files: `scripts/g0/srw/q1_controls.py` (`random64`, `norm_matched64`, dev statistic accumulator, `write_controls_json`), test `test_srw_q1_controls.py`.

**WP4 Q1 runner (after WP0-WP3)**
- Files: `scripts/g0/srw/q1_run.py` (argparse with `--precisions`, `--stages`, `--languages`, `--max-sentences`, `--optional-int6-restore`; stage order of 3.9; wandb), test `test_srw_q1_run.py`. Then smoke job on Ada (WP8).

**WP5 Q1 analysis (FVU cross-language part can start now; rest after WP0)**
- Files: `scripts/g0/srw/q1_analysis.py`, `scripts/g0/srw/run_q1_analysis.py`, `scripts/g0/srw/q1_fvu.py`, tests `test_srw_q1_analysis.py`, `test_srw_q1_fvu.py`. Outputs `out/srw/q1_geometry/`, `out/srw/q1_restoration/`, `out/srw/q1_fvu/`. The verdict paragraphs are written by Opus.

**WP6 Q2 (fit code parallel with WP1-3; runner after WP0)**
- Files: `scripts/g0/srw/q2_fit.py` (statistics, CV, ridge, RRR, oracle subspaces, spans, principal angles), `scripts/g0/srw/q2_deltas.py` (affine and fixed-subspace deltas), `scripts/g0/srw/q2_run.py`, `scripts/g0/srw/q2_analysis.py`, tests `test_srw_q2_fit.py`, `test_srw_q2_run.py`, `test_srw_q2_analysis.py`. Output `out/srw/q2_lowrank/`.

**WP7 Q3 (generation and LID parallel with WP1-3; runner after WP0)**
- Files: `scripts/g0/srw/q3_prompts.py`, `scripts/g0/srw/q3_generate.py`, `scripts/g0/srw/q3_run.py`, `scripts/g0/srw/q3_lid.py`, `scripts/g0/srw/q3_analysis.py`, `scripts/g0/srw/prereg/{q3_siblings.json,q3_sets.json,q3_glotlid_labels.json}`, tests `test_srw_q3_prompts.py`, `test_srw_q3_generate.py`, `test_srw_q3_lid.py`, `test_srw_q3_analysis.py`. Output `out/srw/q3_fallback/`.

**WP8 Ops (after the tests pass; Sonnet/Haiku)**
- Files: `scripts/g0/srw/validate_srw_job.py` (sacct, `GPU 0:`, CUDA warnings, meta complete, gates, expected files, sha256 after fetch, artifact hashes incl. G-ART6) with `test_srw_validate_job.py`.
- Actions (each logged in `progress.md`, none without checking for a HOLD line): prerequisites 6.1; smoke J1/J2/J3; full J1 + J2, then J3; fetch to `transfer_runs/srw-q*-<jobid>/`; `wandb sync` from the login node.

**Ordered checklist**
- [ ] WP0 (tests, then code)
- [ ] WP1, WP2, WP3, WP6-fit, WP7-generate/lid/prompts, WP5-FVU-cross-language (parallel)
- [ ] WP4, WP6-run, WP7-run
- [ ] WP8 prerequisites 6.1 and smoke jobs; resolve OPEN-1, -3, -4, -5, -7, -8 from the smoke outputs
- [ ] J1 and J2 full, then J3
- [ ] WP5, WP6-analysis, WP7-analysis; Opus writes the verdicts against sections 3.1, 4.1, 5.1; macros into `paper/srw/shared/numbers.tex` with source comments; papers updated to the decided wording

## 9. Pre-declared sensitivity analyses added after Q2 (before Q1/Q3 results are opened)

Dated 2026-12-08. Source: `out/srw/q2_lowrank/opus_analysis.md` section 3 (Opus analysis run at explicit user request; written by Sonnet). Q1 job 120402 and Q3 job 120404 were still running when this section was written and no Q1/Q3 result had been opened. These analyses are exploratory and pre-declared; they do not enter the Holm families or the pre-registered rules above, and no numbers are stated here. They must be reported alongside the pre-registered results, not instead of them.

### 9.1 Q1 (energy-based geometry and nm64 controls)
- **B (CPU): dense-feature contamination of controls.** Re-run the Q1 group-minus-nm64 contrasts excluding every nm64 control draw that contains a flagged feature (6810, 1041, 4667, 1178; list in `out/srw/q2_english/q1_controls_flagged_features.csv`, check against the full `controls_q1.json`, since the smoke file showed contamination in English, Portuguese and Hindi draws). Report the contrast with and without exclusion and the number of excluded draws per language.
- **A (CPU, after J1): energy is not loss.** Pair every "error term holds X%" statement with its loss share (Q2 `rescue_error`). Compare share and energy (restoration share vs held-out R2) for span vs haar0 vs rdict, and group vs nm64. Read the J1 `flip_counts` for features 6810, 1041, 4667 and 1178.
- **C (optional, GPU small): coordinate-334 covariate.** Per-sentence magnitude at coordinate 334 as a covariate in the within-language FVU test (not stored in J1), and per-token geometry recomputed with coordinate 334 projected out.

### 9.2 Q3 (E1 excess harm)
- **Draw-0-only dE recompute (CPU, decisive for the English/Japanese question).** Recompute English and Japanese dE and the Q3 switch measure using only uncontaminated control draw 0 (English has 2 of 3 control draws with flagged features in the Q2 follow-up, Japanese 1 of 3). Interpretation rule fixed now: if English's INT4 harm drop disappears with draw 0 only, the English result is treated as a control artifact. This cannot explain Portuguese or Sundanese.
- **Exploratory Spearman (CPU).** Spearman correlation of E1 dE against per-language whole-residual restoration share and against per-language loss gap (Q2 `restoration_by_language.csv`), as the exploratory test of the alternative that damage lives downstream of layer 12. Labelled exploratory; not in any Holm family.
- **Optional GPU (small).** Teacher-forced English NLL with K64 ablated with and without feature 1041, at full precision and INT4.


### 9.3 English K64 ablation with and without feature 1041 (pre-registered 2026-12-08 ~18:30 UTC, before the job ran; Opus)

Written before any output of this job existed. It makes the "Optional GPU (small)" item of 9.2 concrete. The analysis is exploratory and stays outside every Holm family. Code: `scripts/g0/srw/eng1041_run.py` (entry `srw.eng1041_run:main`; it wraps the frozen `phase1_func_run:main`, the same code as the E4/E1 `gptq-func-eval` jobs, and only replaces the configuration list), `scripts/g0/srw/eng1041_analysis.py`, tests in `scripts/g0/tests/test_srw_eng1041.py`. Output: `out/srw/eng1041/`.

**Why.** English's 4-bit harm drop (E1 dE -0.0187; -0.0162 with clean control draw 0 only) survives control decontamination (9.2), but English's K64 group itself contains feature 1041 at rank 1. Feature 1041 is dense: it fires on 29-34% of tokens in seven other languages (`out/srw/q2_english/report.md`). The open question is whether the drop belongs to English's language features or to ablating this one dense feature.

**Run.** GPTQ weights through `run_gptq.sbatch ... wrap`, states FP and INT4, split `eval`, `--n-eval 300`, batch size 32, max tokens 1024, all 27 roster languages, so the batches are identical to the E1 jobs. Configurations (manifest `reports/functional_validation/groups_manifest.json`; English ranked list `groups.eng_Latn.all`, 1041 is at rank 1 and rank 65 is 6490):
- `zero_K64@eng_Latn` (the original 64 features) and `ctrl{0..4}_K64@eng_Latn` (all 5 manifest control draws), on English text. These anchor the run to E1.
- `zero_K64m1041@eng_Latn`: the 63 features without 1041, on English text. This is the PRIMARY variant.
- `zero_K64r1041@eng_Latn`: 1041 replaced by the rank-65 feature, so the group keeps 64 features, on English text. Secondary.
- `zero_f1041`: feature 1041 alone, on the text of every one of the 27 languages. Descriptive.

**Quantities.** English, token-weighted ratio of sums as in E1, state s in {FP, INT4}. E_X^s(C) = (sum NLL(zero X) - sum mean_{r in C} NLL(ctrl r)) / sum tokens. dE_X(C) = E_X^INT4(C) - E_X^FP(C). Control sets: C_clean = {0, 3} (the two draws with none of the flagged features 6810, 1041, 4667, 1178), C_E1 = {0, 1, 2}, C_all = {0..4}. Delta_1041 = dE_K64 - dE_K64m1041 = [sum NLL(zero K64) - sum NLL(zero K64m1041)]^INT4 - [same]^FP, divided by sum tokens. The controls cancel, so this is control-free. Delta_1041r is the same with K64r1041. Single-feature harm per language: S^s = (sum NLL(zero f1041) - sum NLL(none)) / sum tokens, and dS = S^INT4 - S^FP. CIs: paired sentence bootstrap over the 300 English sentences, B = 10,000, seed 0, percentile 95%.

**Gate G-REPRO (no verdict if it fails).** The new run must reproduce English E1 (`out/srw/e1_amplification/gptq_int4/language_level.csv`: E_fp 0.17281, E_q 0.15413, dE -0.01868, L_fp 3.45072, L_q 3.51675) with C_E1. Each of E^FP, E^INT4, dE, L^FP and L^INT4 must lie within 0.003 nats/token of these values. The job's own `phase1_func_run` gates and the GPTQ INT4 artifact hash check (FROZEN=1) must also pass.

**Decision rule (primary: K64m1041 with C_clean).** Classify the CI of dE_K64m1041 and the CI of Delta_1041 each as below 0, covering 0, or above 0:
- dE_m below 0 and Delta covering 0: **not carried by 1041** (the drop belongs to English's other selective features).
- dE_m below 0 and Delta below 0: **shared** (1041 adds to a drop that exists without it).
- dE_m below 0 and Delta above 0: **not carried; 1041 opposes the drop**.
- dE_m covering 0 or above 0, and Delta below 0: **carried by 1041**.
- any other combination: **inconclusive**.
The same rule is applied to K64r1041 (secondary) and to C_E1 and C_all (sensitivity). These are reported next to the primary result and do not replace it.

**Descriptive (no rule).** S^FP, S^INT4 and dS for all 27 languages; English's rank in S^FP; the number of languages with S^FP at least half of English's S^FP. Any reading that 1041 is functionally non-selective must rest on these numbers, not on the density statistic alone.

**Prior (Opus, before data; recorded because earlier priors were badly calibrated).** Carried 0.45, shared 0.25, not carried 0.20, inconclusive 0.10. The reasoning: 1041 is the top-ranked and densest member of the group, and E1 changes are roughly additive, so a large share of English's small dE could come from a single high-harm feature.

**Not covered.** One GPTQ artifact and one calibration draw; layer 12 only; English only for the group variants; no generation or LID check, so the Q3 switch measure is not recomputed for K64m1041; the sentence bootstrap does not cover the choice of control draws beyond the two clean ones. Even "carried by 1041" would not show WHY ablating a dense feature hurts less at INT4.

**Ada job J5 `srw-eng1041`.** `sbatch -A nlp --exclude=gnode066,gnode068,gnode069,gnode076 -t 02:30:00 --export=ALL,REPO=$SNAP,FROZEN=1,RECORD=1,WANDB_MODE=offline,G0_WANDB=1 $SNAP/scripts/g0/run_gptq.sbatch srw-eng1041-<date> wrap --entry srw.eng1041_run:main --weights gptq -- --out {OUT} --flores-root {BASE}/phase1/data --selectivity {BASE}/out/phase1/p1-mask/eq/selectivity.pt --manifest {REPO}/reports/functional_validation/groups_manifest.json --split eval --n-eval 300 --commit {COMMIT} --precisions FP 4`. A smoke run with `--max-sentences 8` comes first.

### 9.4 Experiment D: two extra GPTQ calibration draws and a matched-L2 Gaussian weight-noise control (pre-registered 2026-12-09, before any D job ran; Opus)

Written before any D output existed. Implementation plan: `docs/superpowers/plans/2026-12-09-experiment-d-seeds-and-noise.md`. Gate source: `out/srw/e1_amplification/report.md` ("Gate") and the 12-07 plan, experiment D. Exploratory with respect to the FLORES devtest reuse (as E1); the decision rules below are fixed now.

**Why.** H2 (the modest, roughly additive 4-bit rise in excess harm, median dE +0.022 [0.006, 0.069]) rests on ONE GPTQ artifact built from ONE calibration draw, with no control for generic weight perturbation. A rise of 1.1-1.2x is the size that failed to replicate elsewhere (Bhandari & Wade 2609.06473).

**States** (Gemma-2-2B, GPTQ INT4 config unchanged; all evaluated with the frozen `phase1_func_run`, preset `floor` = zero K64 + control draws 0-2 + sham, split `eval`, `--n-eval 300`, panel eng_Latn hin_Deva, all 27 languages, so items are a subset of the E1 files):
- `GPTQ-v1`: the existing artifact (sha256 e595f8af...), E1 item file `gptq-func-eval-int4/func_lm_eval_INT4.pt` from the HF dataset repo (not re-run).
- `GPTQ-s2`, `GPTQ-s3`: GPTQ INT4 built from two new calibration pools. They are identical to the frozen pool in every rule (same shards, exclusions, budget 8,192 tokens per language, 128-token passages) except the article-order salt: `gptq-calibration-v1-seed2` and `gptq-calibration-v1-seed3` (frozen pool: `gptq-calibration-v1`). Per-language article overlap with the v1 pool is reported (small Wikipedias may overlap heavily; that is part of the result, not a defect).
- `NOISE4-n0`, `NOISE4-n1`: full-precision weights plus i.i.d. Gaussian noise on exactly the GPTQ target matrices (q, k, v, o, MLP in, gate and out of all 26 blocks). Each matrix's noise is scaled to the Frobenius norm of that matrix's GPTQ-v1 change, ||N||_F = ||W_GPTQ-v1 - W||_F (computed in float32 from the bf16 tensors, then added and cast to bf16). Noise seeds 0 and 1, with a per-matrix generator seeded by (seed, matrix name). Gate G-NORM: the realised bf16 ratio ||W_noise - W||_F / ||W_GPTQ-v1 - W||_F lies in [0.98, 1.02] for every matrix.
- `FP`: rerun once (in the GPTQ-s2 job). Gate G-FP: every language's E_FP equals the E1 value (`out/srw/e1_amplification/gptq_int4/language_level.csv` E_fp) within 1e-6 nats/token (J5 reproduced English exactly).

**Per state** (each new state against the rerun FP): `srw/run_e1_amplification.run`, unchanged. It gives per-language E, dE, Holm flags and the language-cluster CI of median dE (B = 10,000, seed 0).

**Rule S (seeds; decides the direction wording of H2).** A seed passes if its median dE > 0 and the language-cluster 95% CI of median dE excludes 0 (lower bound > 0).
- Both GPTQ-s2 and GPTQ-s3 pass: **direction replicates**. Keep "rises modestly at 4 bits".
- Otherwise: **no stable direction**. Demote to "preserved at 6 and 4 bits" with no direction (remove the median dE and the 18-up/3-down sentence from the abstract and contributions; keep them as single-artifact detail in the appendix).

**Rule N (noise; decides the word "GPTQ" in the rise claim).** dE_GPTQ,l = mean of dE over the GPTQ states that exist (v1, s2, s3) for language l. Delta_l = dE_GPTQ,l - dE_NOISE4-n0,l. Language-cluster bootstrap (B = 10,000, seed 0) of median_l Delta_l and of median_l dE_NOISE4-n0,l. Checked in this order:
1. CI(median Delta) lies above 0: **GPTQ-specific**. GPTQ raises excess harm more than norm-matched noise does. Keep "GPTQ".
2. CI(median dE_NOISE) lies above 0 (and rule 1 did not fire): **generic perturbation**. Write "4-bit weight perturbation" (or "GPTQ, as does norm-matched Gaussian weight noise"), not a GPTQ-specific rise.
3. Otherwise: **inconclusive**. Keep "GPTQ" and state that a norm-matched noise control did not separate the two.
NOISE4-n1 is a replication: its own classification is reported, and a disagreement with n0 is stated next to the primary result.

**Descriptive (no rule).** Per-language Spearman of dE between each pair of GPTQ states. The number of languages with the same dE sign in all three GPTQ states. Whether eng, por and sun are Holm-negative in each GPTQ state. The loss gap of each state (L_q - L_FP, median over languages), noise vs GPTQ. If NOISE4's gap is far larger or smaller than GPTQ's, the comparison is norm-matched but not damage-matched, and the report must say so.

**Prior (Opus, before data).** Rule S: direction replicates 0.6, no stable direction 0.4. Rule N: generic perturbation 0.45, GPTQ-specific 0.20, inconclusive 0.35. Reasons: the rise is roughly additive and tracks perturbation size across quantizers (matched RTN +0.076, legacy RTN +0.139), which points to a generic effect. But isotropic noise of equal norm is usually more damaging per unit norm than GPTQ error, so noise could well show a larger rise (that also counts as generic).

**Not covered.** One model, one layer's SAE, 4 bits only (INT6 seeds not run). Two noise draws. Noise matched on weight norm, not on loss damage (no loss-matched noise level). No new sentences: FLORES devtest reuse as in E1.

**Jobs (at most two at once; about 3.5 GPU-hours in total; GPTQ build about 20 min per job, about 20-25 min per evaluated state):** pool builds for s2 and s3 (Ada login node, CPU, shards downloaded one language at a time to the login node's /tmp and deleted after use); smokes (8 sentences) for GPTQ-s2 and NOISE4-n0; full jobs J6a GPTQ-s2 (FP and 4), J6b GPTQ-s3 (4), J6c NOISE4-n0 (4), J6d NOISE4-n1 (4).
