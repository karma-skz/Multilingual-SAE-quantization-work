# Merge review: `feature/extensions-on-main` (and what to take from `feature/local-final-pipeline`)

Engineering record for the merge, not paper prose (course rule 4: the team writes reports). Questions use ids **M-1 … M-12** so they do not collide with Q1–Q18 in `DECISIONS_FOR_REVIEW.md`. Each has context, options, a default and an `ANSWER:` line for the reviewer. Prepared 2026-10-22 on top of `main` at `e0c3a0a`.

## 1. What this branch adds (code only, nothing run, no results)

| id | file | what it does | switch / default | tests |
|---|---|---|---|---|
| E1 | `scripts/g0/phase1_fidelity.py` | `FidelitySink`: **joint** full-precision / quantized statistics per language and stream (`eq`, `all`): co-firing counts and cross sums → firing-set Jaccard and active-conditioned Pearson, plus raw float64 sums in `fidelity.pt`. `TeeSink` lets it ride alongside the D-035 association sink. | `phase1_run.py --fidelity` (off by default; refused outside `mask`, D-028); `--fidelity-min-union` (default 10) | `tests_torch/test_phase1_fidelity.py`, 14 tests. Includes "survival results bit-identical with and without the sink", brute-force equality per language and pooled, and FP/INT0 perfect. Mutants: 13 of 14 killed; the survivor ("empty eq selection not skipped") is equivalent, since summing an empty selection adds zeros. The `--fidelity` regime guard mutant is killed. |
| E2 | `scripts/g0/phase1_overlap.py` | Overlap of the non-survived sets (r ≤ 0.9) of two saved conditions: Jaccard J, the independence null J0, a one-sided hypergeometric p, and damage-rank Spearman. Reads the `survival.pt` written by `save_outputs`. | CLI only: `phase1_overlap.py RUN_A/survival.pt BITS_A RUN_B/survival.pt BITS_B` | `tests_torch/test_phase1_overlap.py`, 7 tests. Mutants: 10 of 10 killed. |

- **Diff to existing code:** `phase1_run.py` gains 18 lines (the flag, the guard, sink construction, saving) and one changed line (`profile_sink=profile_sink`). Untouched: Duan-derived code, `their_code.py`, its frozen manifest, and `phase1_lib.py`.
- **Test totals on this Windows machine:** torch suite 549 tests, 528 existing plus 21 new. All new tests pass. The existing 17 errors and 7 stdlib failures occur **identically on unmodified `main`** here (Windows; see M-11).
- **What E1 fills:** the gap noted in `reports/survival_method_reassessment.md` §5. `LangPearson` keeps reference-side firing statistics only, and the association sink keeps each condition's own profile. Neither keeps the joint (co-firing / cross-product) statistics.

## 2. The other branch, `feature/local-final-pipeline`: what it is and what is wrong in it

That branch (pushed 2026-10-21, five commits on top of `e4dee77`, the state of 2026-10-02) was built **without knowledge of the post-2026-10-02 work on `main`**. It extends the `src/` HF pipeline that `main` discarded on 2026-10-16 (post-mortem in `reports/progress_log.md`).

| item on that branch | assessment against `main` | what this branch does with it |
|---|---|---|
| RQ0 claim: Duan's 81 / 51 % is explained by **quantization axis** (per-input-channel 58.1 % at INT6) | **Wrong.** `reports/audit_our_vs_duan.md` (R2/R5, Duan's own code): the cause is the **missing BOS**. With BOS their code gives 99.97 / 97.5 %. The per-input-channel match was a coincidence. | Not ported. |
| H2 "selective features survive *better* at INT6" (+1.9 pp, McNemar p = 0.005; HF pipeline) | **Pipeline-dependent.** `main` T2 (Duan's quantizer, mask/eq) gives −1.44 pp, Holm 0.128, i.e. null. Both agree there is no selective fragility. | Not ported; see M-9. |
| Selectivity re-tagging over 28 "languages" (`cmn_Hans` alias counted twice) | A bug of that branch only. `main`'s roster (`reports/g0/phase1_languages.json`) has 27 unique codes. | Not applicable on `main`. |
| Paper (`paper/main.tex`), viva deck, README prose | **AI-generated reports**, which break course rule 4 (`project_guidelines.txt`). | Not ported; see M-10. |
| Firing-set Jaccard / active-conditioned Pearson | Sound idea; missing on `main`. | **Ported as E1** on Duan's quantizer, mask regime. |
| RTN-vs-pruning overlap with independence null | Sound idea; planned in the proposal (Jaccard of damaged sets), not built on `main`. | **Ported as E2** (analysis only); pruning itself is M-4. |
| Wanda / magnitude pruning, Llama-3.2-1B, layers 3 / 20, TopK-gate view, layer-12 restoration | Results exist only on the HF pipeline (WikiText-2, BOS present, per-row quantizer). | Not ported; specs and questions in M-4 to M-8. |

## 3. Questions

## M-1. What happens to `feature/local-final-pipeline`?  [HIGH]
- **Context.** It conflicts with `main` almost everywhere: it restores `src/`, rewrites the README and paper, and states the wrong RQ0 explanation. Its unique, sound ideas are ported here as E1 and E2.
- **Options.** (a) Keep it as an archive branch; never merge. (b) Cherry-pick specific files (its result JSONs under `reports/`, e.g. Llama and Wanda runs) as clearly labelled "HF-pipeline, historical" evidence. (c) Merge it (not recommended).
- **Default:** (a).
- ANSWER:

## M-2. Adopt E1 (firing fidelity) as an amendment, and when to run it?  [HIGH]
- **Context.** E1 adds no GPU pass of its own. It rides along with a `run_survival` pass, at the cost of one extra sparse FP cache on the host and about 9 × 27 × 16,384 float64 sums per stream on the GPU (≈ 30 MB per stream). FLORES dev and devtest have both been examined already, so any E1 result on them is exploratory (reassessment §5).
- **Options.**
  - (a) Adopt as "additional, pre-specified before running". Record a D-entry with a reading rule fixed in advance (proposed: descriptive only; report Jaccard and active-conditioned survival per rung next to Pearson survival; no confirmatory test). Add `--fidelity` to the next scheduled mask/eq run.
  - (b) Adopt the code but do not run it until a fresh evaluation split exists.
  - (c) Reject.
- **Default:** (a), with the decision id assigned by the reviewer (next free on `main` is D-043).
- ANSWER:

## M-3. Adopt E2 (overlap analysis)?  [MEDIUM]
- **Context.** The overlap analysis is meaningful mainly between quantization and pruning (M-4). Between two quantization rungs it only shows the expected near-nesting.
- **Options.** (a) Adopt now, unused until M-4. (b) Adopt only if M-4 is yes. (c) Reject.
- **Default:** (b).
- ANSWER:

## M-4. Pruning (part of Q8): go or no-go?  [HIGH if go; Q8 is still unanswered]
- **Context.** The proposal plans "Jaccard overlap of damaged feature sets between quantization and pruning". `PLAN.md` lists pruning among the things to cut first if time is short.
- **Prior art.** Duan §4.4 already reports RTN-INT6 versus matched magnitude pruning (J 0.79–0.86, Spearman 0.98). Borobia et al. (2026) study Wanda and magnitude pruning on Gemma-2-2B and Llama-3.2-1B. Novelty would be limited to the language-selective / tier angle.
- **Port specification if go.**
  1. Add Duan's own `magnitude_prune_tl` (pristine line 335) and `pruning_search_match_target` (line 626) to `THEIR_FUNCTIONS`, then run `their_code.py freeze`.
  2. Calibrate magnitude sparsity to INT6 perplexity **under `mask`** (their 0.1625 was calibrated without BOS and does not transfer).
  3. Wanda, if wanted, is new code: score |W|·‖X_j‖₂ on TL's input-major weights, input norms from FLORES **dev** only, per-output-row pruning. It needs tests, mutants and a D-entry.
  4. Run as extra rungs of `run_survival` (this needs a small generalisation of the `bits` key; to be designed), then compare with E2.
- **Reference only (other pipeline, not comparable).** On the HF pipeline (WikiText-2, BOS present), per-input-channel INT6 versus Wanda 40 % at matched perplexity gave J = 0.70 against J0 = 0.32 (99.1 % of the INT6 non-survivors shared). Files: `reports/phase0_formal_replication_gemma-2-2b.json` on the other branch.
- **Options.** (a) Magnitude only, Duan's code. (b) Magnitude and Wanda. (c) No pruning.
- **Default:** (c) unless time allows; then (a).
- ANSWER:

## M-5. Llama-3.2-1B (part of Q8): go or no-go?  [MEDIUM]
- **Context.** The SAE `seonglae/Llama-3.2-1B-sae` is in SAELens format; its config was checked on 2026-10-20. Key settings: `blocks.12.hook_resid_pre`, TopK k = 48, 14,336 latents, `apply_b_dec_to_input`, `prepend_bos: true`, context 512.
- **Open technical risk.** `target_tl_weight` and Duan's quantizer use TransformerLens weight names. Llama-3.2-1B uses grouped-query attention, so TL's K/V weight shapes and names differ (`_W_K`/`_W_V`) and need a tested check first. `LAYER`, `SAE_ID` and the hook are constants in `phase1_run.py`.
- **Reference only (HF pipeline).** INT6 survival 87.8 % (Gemma 97.2 % in the same pipeline). FP reconstruction FVU 0.27, mean L0 exactly 48.
- **Options.** (a) Port with the GQA check as task 1. (b) No-go.
- **Default:** (b) given the deadline.
- ANSWER:

## M-6. Layers 3 and 20?  [MEDIUM]
- **Context.** The proposal calls them pre-named exploratory additions. `phase1_run.py` hard-codes `LAYER = 12` and `SAE_ID = layer_12/width_16k/canonical`, and `phase1_func_run.main` asserts layer 12.
- **Port specification.** Add `--layer` (default 12, so the baseline is unchanged) and select `layer_{L}/width_16k/canonical`. Leave the functional study at layer 12.
- **Reference only (HF pipeline).** INT4 survival: layer 3 59.8 %, layer 12 28.5 %, layer 20 35.1 %. Depth is non-monotone.
- **Options.** (a) Port and run tagging and survival at L3 and L20 in mask/eq. (b) No.
- **Default:** (b) unless the team wants a depth figure.
- ANSWER:

## M-7. TopK-gate view of the JumpReLU encoder?  [LOW]
- **Context.** This reads the same encoder through a TopK gate. It is an untrained probe. In the HF pipeline it changed INT6 survival only slightly (97.2 → 95.7 %).
- **Default:** do not port.
- ANSWER:

## M-8. Layer-12 whole-residual restoration result from the other branch: use as a cross-check?  [LOW]
- **Context.** On the HF pipeline (FLORES, per-output RTN INT6, all blocks quantized):
  - restoring the entire layer-12 residual recovered 27.4 % [23.6, 31.0] of the INT6 cross-entropy increase;
  - with only blocks 0–12 quantized it recovered 100 % in every language;
  - restoring the 256 non-survived features gave +3.0 pp over matched controls in the low-resource tier.
- **Relation to `main`.** The functional study on `main` has `donor_resid` / `rescue_full` (`phase1_func_intervene.py`, `phase1_func_run.py`), so it can measure the same ceiling on Duan's quantizer.
- **Options.** (a) Note only. (b) Ask the functional study to report its `rescue_full` ceiling so the two can be compared.
- **Default:** (a).
- ANSWER:

## M-9. The other branch's matched-survival result (H2 +1.9 pp): report anywhere?  [MEDIUM]
- **Context.** It differs from `main`'s confirmatory T2 (−1.44 pp, null) in pipeline, quantizer and matching:
  - pipeline: HF bf16 eager versus TransformerLens;
  - quantizer: per-row versus Duan's shared q/k/v scales;
  - selectivity: token-level shuffle null, no bootstrap stability rule, Mandarin counted twice;
  - matching: nearest neighbour on (log rate, log peak) versus firing-rate quintiles.

  Covariate-adjusted, its INT6 effect was itself not significant (OR 1.38, p = 0.084).
- **Default:** do not report; `main`'s T1–T3 are the confirmatory family. Both lines agree on "no selective fragility" and "tier effect for all features".
- ANSWER:

## M-10. AI-written prose on the other branch (paper, deck, README)  [HIGH]
- **Context.** `project_guidelines.txt` rule 4: "You are not allowed to use AI to generate reports wherever relevant." `paper/main.tex`, `presentation/AlwaysLate_Final_Viva.*` and the README on `feature/local-final-pipeline` were generated by an AI assistant. `main` already states the team must write the paper.
- **Options.** (a) Discard them; the team writes the paper and slides from `reports/phase1_summary.md` and the result files. (b) Use them only privately, to see which numbers exist, and write all prose from scratch.
- **Default:** (a).
- ANSWER:

## M-11. Tests fail on Windows checkouts (pre-existing)  [LOW]
- **Context.** On Windows with `core.autocrlf=true`, unmodified `main` fails 7 stdlib tests (vendor byte hashes, manifest, reproduce-script comparison) and 17 torch tests. Cause: checked-out files become CRLF, so byte-exact checks fail. Linux on Ada is unaffected.
- **Options.** (a) Add a `.gitattributes` that keeps `third_party/**` and other byte-checked files untouched (`-text`) and checks scripts out with `eol=lf`. (b) Leave it; Windows teammates use WSL.
- **Default:** (a), as a separate small commit by the reviewer (not done here, to keep this branch code-only).
- ANSWER:

## M-12. README link to a non-existent SAE  [LOW]
- **Context.** `README.md` line 85 links `seonglae/gemma-2-2b-l12-topk-16k`. The HF API returns 401 for that repository (checked 2026-10-20). The proposal's Llama SAE is `seonglae/Llama-3.2-1B-sae`, which exists and is public.
- **Default:** replace the link if M-5 or the proposal still lists it; otherwise drop the line.
- ANSWER:
