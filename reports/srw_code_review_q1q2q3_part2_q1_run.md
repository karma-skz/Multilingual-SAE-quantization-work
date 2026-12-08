# SRW code review, part 2: the Q1 runner (`q1_run.py`)

Reviewer: independent adversarial review agent, 2026-12-07. Scope: `scripts/g0/srw/q1_run.py` and `scripts/g0/tests/test_srw_q1_run.py`, and how the runner wires `q1_geometry`, `q1_deltas`, `q1_controls`, `common`, `restore_engine` and `gap_stats`. Read against spec `docs/superpowers/plans/2026-12-08-q1-q2-q3-experiment-specs.md` (sections 2, 3, 6), the pinned `phase1_func_run.py` / `phase1_func_intervene.py` / `phase1_lib.py`, `gptq_ext/{run_with_weights,states}.py` and `scripts/g0/run_gptq.sbatch`. The other modules were reviewed in part 1 (`reports/srw_code_review_q1q2q3_part1.md`) and were not edited here. The question: is there a logical problem that would silently confound a Q1 result, or make the J1 job fail?

## Verdict

**Fixed; one open blocking risk that only the Ada smoke job can settle (run time).** Stage order, weight states, signs, BOS handling, donor layers and the dev/devtest separation are wired correctly (checked by reading and by 24 mutations, all killed now). Five defects were fixed with regression tests that fail on the old code:

1. **Host-RAM blocker (full run only).** The ISO control called `iso_rows` on all ~442,600 eval tokens at once. It works in float64 with about four [N, 2304] temporaries (about 33 GB) on top of about 25 GB already held: about 57 GB against `--mem=40G`. The full J1 would have been OOM-killed in stage B. The smoke job could not have shown this, because it has about 50,000 tokens.
2. **G-ID could not fail** (part-1 finding WP4-1, in this file). It now checks an independent error term built with the SAE's own `decode`.
3. **G-DONOR could be skipped, and `complete: true` could be written over a failed aborting gate.** This happened when an earlier run (crash or time limit) had already finished the restoration stages.
4. **Missing gates.** There was no check that the `none` baseline of each family file is identical (paired contrasts need this), and no split check at layers 6 and 18.
5. **G-FVU, and the G-BRIDGE reference files, could be vacuous.** G-FVU was skipped for a language-only subset that has all 300 sentences. G-BRIDGE silently passed as `None` when the reference files were absent. On Ada they ARE absent under the expected names (see Remaining risks R-2).

Open: the run time of the per-token SVD families (`span`, `cospan`, `haar0/1`, `rdict`) is unknown on the GPU. A CPU benchmark suggests the full job may not fit in 6 h; see "Time". The family order was changed so that E and every cheap family finish before the SVD families start.

Tests: `.venv/bin/python -m pytest scripts/g0/tests/test_srw_q1_run.py -q` gives 50 passed (was 36). `pytest scripts/g0/tests/ -k srw` gives 449 passed, 0 failed. Final sha256: `q1_run.py` `658781b9...24ae5`, `test_srw_q1_run.py` `82bf6a05...4ae5`. **The Ada snapshot `phase1/repo_srw_20261207` was copied at 17:26 and holds the OLD `q1_run.py`: it must be redeployed before the smoke job.**

## Bugs fixed (exact changes in `scripts/g0/srw/q1_run.py`)

| # | defect | change | regression test (failed before, passes after) |
|---|---|---|---|
| F-1 | ISO rows built in one float64 call (about 33 GB of transients for the full run; OOM under 40 GB) | new `ISO_CHUNK = 32768` and `iso_rows_chunked(rows, n_dx, dtype)`. It fills one float32 [N, d] tensor chunk by chunk. The result is bitwise equal to the unchunked call, because each token's draw depends only on (lang, sent, pos) and numpy's normal stream is prefix-stable. `stage_B` calls it instead of `qg.iso_rows` | `test_iso_rows_run_in_bounded_chunks_and_equal_the_unchunked_draw` (chunk 7 splits sentences; bitwise equal to one call) |
| F-2 | G-ID was tautological: `delta_vectors()["de"]` IS `dx - dr` (part-1 WP4-1). Also it only looked at the first 2048 rows, i.e. the first language | new `gate_identity_decoder`: de = (x_fp - decode(a_fp)) - (x_q - decode(a_q)); max |dx - dr - de| / |x_fp| < 1e-4. The tolerance is relative to |x|, not |dx|, so a one-ulp dx cannot fail spuriously. It runs on 2048 rows strided over all languages (`_strided`) | `test_g_id_fails_for_a_decoder_that_is_not_a_w_dec_plus_b_dec` (decode scaled by 1.1: abort; normal run: max < 1e-5) |
| F-3 | Restoration stages finished in an earlier invocation that ended before G-DONOR: the next invocation had `did_restoration` False, so G-DONOR never ran and `complete: true` was written. More generally, `complete` ignored failed aborting gates kept in `gates.json` | `run_q1`: G-DONOR runs if this invocation restored anything OR (any `C_*`/`C6_*`/`E` stage is done AND `G-DONOR` is not ok). Before `write_meta(ctx, True)`, any gate with `ok False` and `abort True` raises `GateError` | `test_g_donor_runs_on_a_resume_whose_restorations_finished_earlier`, `test_complete_is_never_written_over_a_failed_aborting_gate` |
| F-4 | Nothing checked that each family file's `none` equals the others'. Paired contrasts (span - all, group - controls, ...) take each share from its own file. Nondeterministic kernels, another node after a resume, or a family run in the wrong state would silently unpair them | new soft gate `gate_none` -> `G-NONE:INT{4,6}_<family>`: per-sentence `nll` and `ntok` of `none` bitwise equal to `restore_INT{bits}_bounds.pt`. Run for every non-bounds family and for E. Skipped (None) only if bounds was not run in the directory | `test_none_baseline_of_every_family_is_checked_against_the_bounds_file` (a 1e-9 drift in the codes family is flagged, soft) |
| F-5 | `full_L6`/`full_L18` are scored against `none` computed through the layer-12 split, but the layer-6/18 split was never checked against the full forward (part-1 WP4-2) | new `gate_split_layer` -> `G-SPLIT:6`, `G-SPLIT:18` (abort) in `setup_gates` | `test_split_at_an_extra_layer_is_gated` |
| F-6 | G-FVU was skipped for any `--languages` subset, although the FVU reference is per language (part-1 WP4-3) | `Ctx.full_sentences = not max_sentences or max_sentences >= 300`; G-FVU and the "reference missing" abort use it. `ctx.complete` (27-language macro bridge) is unchanged | `test_fvu_gate_runs_for_a_language_subset_with_every_sentence` (wrong reference: abort; `--max-sentences 3`: skipped) |
| F-7 | G-BRIDGE reference files missing gave `ok: None`, i.e. a silent pass. On Ada they are deployed under other names (R-2) | in the real job (`require_refs`) with all sentences, missing references give `G-BRIDGE ok: false` (soft, still not an abort) and `bridge_ok: false`. The bridge detail also records `batching_identical_to_old_jobs` and `max_abs_diff` per state and language | `test_missing_bridge_references_are_a_visible_soft_failure_in_the_real_job` |
| F-8 | Spec outputs missing: "the dev statistic used" (3.7) and "the distribution of k_t and the share of dropped columns" (3.6 #10). Both exist only inside the job | Esel saves `dev_statistic_q1.pt` ({split, definition, m: {code: float64 [F]}, languages}). Stage B saves `span_rank_INT{4,6}.pt` ({idx, lang, sent, pos, k, n_union, rtol} for 4096 strided tokens; `n_union - k` = dropped rows) | `test_dev_statistic_and_span_rank_sample_are_saved` (m reproduces `group_sum_m`; `n_union` = geometry `cnt_union`) |
| F-9 | `fidelity_sent_*.pt` had no language list (row index = run index, which is ambiguous for subsets). `stages.json` had no node record, so a resumed run on another GPU was invisible | `fidelity_sent_*` gain `languages`, `state`. Every stage record gains `host`, `gpu`, `slurm_job` | `test_sentence_fidelity_agrees_with_the_restoration_files_of_the_same_state`, `test_controls_are_selected_before_any_int4_restoration_and_stages_record_their_node` |
| F-10 | Order vs time limit: E (a pre-registered H-Q1 family) ran after the slow SVD families | `SVD_FAMILIES = ("span", "random")`. Order is now bounds, codes, floor, bos, layers, **E**, span, random, then optional C6. Esel still precedes every restoration | asserted in the order test above |

Coverage tests added for correct code that the old suite did not protect (mutants that survived before): `test_e_recipient_is_the_int4_model` (E run on the FP model), `test_language_subset_uses_run_indices_for_configs_and_roster_indices_for_selectivity` (index mix-ups that only show on a language subset, i.e. in the smoke job), `test_e_configurations_restore_exactly_the_feature_sets_of_controls_json` (rand64/nm64 swapped), and the fidelity test above (INT4 sentence fidelity from FP rows; bounds file without INT4 fidelity).

## Mutation testing (scratch copy, not the repo)

Script: `/tmp/claude-1000/s/957272452120/scratchpad/mutate.py`. Against the ORIGINAL suite, 8 of 20 mutants survived: E recipient FP; E config index = roster index; group policy with run index; rand64/nm64 swapped; G-FVU never runs; bounds without INT4 fidelity; INT4 sentence fidelity from FP rows; Esel after C. Also ISO seed per state, which is a design choice, see J-1. With the fixes and new tests, all of them are killed (M3, M16, M19 re-run with patterns adapted to the new code). One survivor remains, and it belongs to `q1_geometry`: all tokens of a sentence getting the same ISO direction (pos ignored) is not visible from the runner's outputs. `q1_geometry`'s own `iso_rows` test must cover it.

## Checks requested, with the outcome

1. **Stage order and weight state.** `setup gates (FP) -> FP -> B (FP rows, FLOOR = FP with batching (7, None), then INT6, INT4) -> Esel (FP then INT4 on dev ids) -> donors (FP; built lazily after B) -> C cheap -> E -> C span/random -> C6 -> G-DONOR (FP) -> restore`. Every transition goes through `enter_state`: `restore()` then G-STATE equal, then `quantize(b)` then G-STATE differs. Correct.
2. **Geometry inputs.** `geometry_rows(S, x_fp=a_["x"], x_q=b_["x"])` is the right order (mutation killed). BOS is excluded by `collect_rows`, which refuses a valid BOS column. Keys are identical for INT states (same batches; checked with `_same_keys`) and aligned by (lang, sent, pos) for FLOOR. FLOOR is two batchings of the same FP state (mutation "FLOOR after quantize" killed). ISO is `x_fp + |dx_t| u_t` with |dx_t| from the matching INT geometry rows in the same order, cast to the model dtype, so the norm is matched up to bf16 rounding.
3. **Dev statistic.** FIT batches only (`DevStatAccumulator` refuses any split but dev). a_fp from the FP pass and a_q from the INT4 pass, content rows only (tests; mutation "swap" killed). `controls_q1.json` is written in stage Esel, which precedes every C and E stage. `stage_E` refuses to run without a finished Esel. Selection never touches devtest: `sel` and `man` are dev-built, and G-DISJ runs before any pass.
4. **Per-family `none`.** Previously unchecked; now G-NONE (F-4). Sentence draws are identical by construction: the same `eval_d` ids and batches in every file, and the analysis must use one `gap_stats.share_table` D for all tables.
5. **Layers 6/18.** Donors come from `S.lower_at(L)` in the FP state, codes only at L12. Configs `full_L{L}` carry `layer=L`, so the engine uses `lowers[L]`, `uppers[L]` and `donors[L]`; a cache of the wrong layer raises (mutation killed). The hook is checked by `G-HOOK:L`, the split by the new `G-SPLIT:L`.
6. **Lazy donors.** Built once per process in a G-STATE-verified FP state; rebuilt and compared bitwise by G-DONOR after the quantized passes (now also on resume, F-3). Note (part 1): G-DONOR's "patch with own rows" half is trivially true; the bitwise rebuild is the real check.
7. **< 64 selective features.** The policy (skip in E, record in `controls_q1_policy.json`, meta and wandb) is correct but **moot for the real data**: in `groups_manifest.json` every one of the 27 languages has at least 73 selective features (por_Latn 73, rus 83, ukr 84; `sizes[code]["K64"] == 64` everywhere). No language is skipped in J1.
8. **`full` vs `full_bos`.** `full` = the `donor_resid` kind (exact donor rows, bitwise equal to the old `rescue_full`). `full_bos` and `full_L*` use the delta path `bf16(float32(x_q) + (x_fp - x_q))`, which differs from `x_fp` by one or more bf16 steps in coordinates where |x_q| / |x_fp| > about 2^16 (measured here: first mismatch at ratio 6.9e4). The engine's `stats[...]["sum_resid2"]` measures exactly this. The `full_bos - full` contrast therefore contains a tiny non-BOS term; negligible, but check it in the smoke job (item S-10).
9. **Resume and fingerprint.** fingerprint = sha256(args without out/stages/optional-int6/wandb-project/argv/snapshot, spec sha256, sha256 of every `srw/*.py` and the pinned files, artifact hashes from `weights_manifest.json`, input sha256s). A resumed run cannot mix code, spec, args, artifacts or inputs; files are re-verified by sha256 before a stage counts as done. Not in the fingerprint: `gptq_ext/*.py`, `their_code.py`, `g0_wandb.py`, the GPU/node, torch nondeterminism. The node is now recorded per stage (F-9), and G-NONE catches baseline drift after a cross-node resume (F-4). Remaining hole: B geometry (node 1) and C (node 2) can come from different nodes; that is visible in `stages.json`.
10. **wandb and provenance.** Project `anlp-project` (wandb_schema_v2). Name `srw-q1-<SLURM_JOB_ID>`. The config holds commit, snapshot, spec, code, artifact and input hashes, seeds and versions; the summary holds gates/*, seconds/*, sha256/* of every output, and headline point values (median cos, phi_flip pool, rec and macro share of all/error/full). Offline by default. A resumed job reuses `wandb_run_id.txt` (resume="allow"), so two offline dirs with one id must both be synced. Output files are not uploaded to wandb (hashes only), which is consistent with the HF-archive policy. `provenance.json` holds the sha256 of every output.
11. **Vacuous gates (after the fixes).** Still vacuous by design: G-FVU on a sentence subset (None); G-NONE when bounds is not in the directory (None); G-BRIDGE outside the real job (None). G-FULL is weak: total gain over all languages > 0 (see J-3). G-STATE "differs" passes if a single parameter changed.

## Memory (host; `run_gptq.sbatch` requests `--mem=40G`, `-c 6`; the spec command keeps it)

Measured inputs: 442,613 eval content tokens (rows of the old FP file; d = 2304), so one float32 row set is 4.08 GB and one bf16 donor layer 2.04 GB. Base: FP clone 5.2 GB + two GPTQ artifacts about 4.05 GB each (2.03 G target params, bf16, host) + Python/CUDA about 3 GB, about 16.4 GB in total.

| phase | held | peak estimate |
|---|---|---|
| artifact builds (start) | clone + calibrator originals 4 GB + artifacts | about 17 GB |
| B, FLOOR alignment | rows_fp, rows_fl and two aligned copies (`qg.align` copies both), 4 x 4.08 | **about 33 GB** (tightest point) |
| B, INT state + ISO (after F-1) | rows_fp, rows_q, x_iso float32 + one float64 chunk (about 2.4 GB) | about 31 GB |
| B, INT state + ISO (before F-1) | + about 33 GB float64 transients | about 57 GB: OOM |
| C/E | 3 donor layers (6.1 GB) + L12 codes (sparse, about 0.4 GB) | about 23 GB |
| G-DONOR | + one rebuilt layer | about 26 GB |

Headroom at the tightest point is about 7 GB. If the smoke's MaxRSS extrapolates above 36 GB, either request `--mem=48G` or reorder only `rows_fl` into the FP key order (saves 4 GB). Formula: MaxRSS_full ≈ MaxRSS_smoke + 37 KB x (442,613 - N_smoke).

## Time (`-t 06:00:00`)

Reference throughput (spec 0.1): one configuration over all 27 languages is about 4.6 min. Estimate for the full INT4 part: artifacts 38 min, setup 3, FP 5, B 15, Esel 3, donors 5. Cheap C families: 12 configs + 5 recomputed `none` passes = 17 passes, about 78 min. E: 10 configs + none, about 51 min. Span/random: 5 configs + 2 nones, about 32 min, **plus the SVD cost**. G-DONOR 6 min. Total without SVD about **3.9 h** (the spec's 3.3 h omits the 8 recomputed `none` passes, about 37 min).

The SVD families do one batched `torch.linalg.svd` of [128, k_t, 2304] per 128 tokens and per configuration. `span`, `cospan`, `haar0` and `haar1` (the last two to get k_t) and `rdict` (twice) make 6 SVD passes at INT4, plus 2 in C6. CPU benchmark here (6 threads, k = 200): 1.8 s per 128 tokens, i.e. about 1.7 h per pass over 442k tokens. The same work through a Gram matrix + `eigh` took 0.21 s (about 8x faster). The GPU time is unknown. To fit, the 6 passes must average ≤ 20 min each (≤ 0.35 s per 128-token chunk). This is **the blocking unknown**. Options if the smoke shows it does not fit:
- (a) resume in a second job: same command, same `--out`; stages resume, and the artifacts are rebuilt (38 min);
- (b) part-1 owner of `q1_deltas`/`restore_engine`: compute the basis by Gram + `eigh`, or cache the per-batch basis so that span/cospan/haar/rdict share one decomposition (6 SVD passes become 2).

C6 is skipped automatically if the remaining time is short (`next_precision_fits`).

## Findings in modules reviewed by part 1 (not edited here)

- `q1_deltas` / `restore_engine`: the repeated per-config SVD (time, above). Recommendation (b).
- `q1_geometry`: `*_on` = F- and `*_off` = F+, the opposite of `q1_deltas.flip_on/flip_off` (part-1 R-11; the analysis must rename the columns). `iso_rows` holds about 4 float64 [n, d] arrays (the runner now chunks it; any other caller must too).
- `q2_run.py`: defaults `--bridge-fp/--bridge-int4` = `out/srw/q1_ref/func_lm_eval_{FP,INT4}.pt`, the same names that are absent on Ada (R-2).

## Remaining risks and judgement calls

| id | item | recommendation |
|---|---|---|
| R-1 | Run time of the SVD families (above) | blocking until the smoke timing is in; decide (a) or (b) before J1 |
| R-2 | **Ada `q1_ref/` file names**: progress.md (2026-12-07 17:2x) lists `legacy_func_lm_eval_FP.pt` and `gptq_func_rescue_int4_func_lm_eval_INT4.pt`; the runner and `q2_run` read `func_lm_eval_FP.pt` and `func_lm_eval_INT4.pt` | before the smoke: copy (do not rename) both to the expected names in the new snapshot's `out/srw/q1_ref/` and check their sha256 (6b422c53... and 75eb2432...). Without this, G-BRIDGE is now `false` (F-7); before F-7 it was a silent `None` |
| R-3 | Ada snapshot predates every fix | redeploy a plain copy with a new COMMIT note; the spec/code sha256s change, so use a fresh `--out` name |
| R-4 | Host RAM headroom about 7 GB in stage B | extrapolate from the smoke MaxRSS (formula above) |
| R-5 | Smoke as specified (`--max-sentences 20`) makes G-FVU skip and makes the per-sentence bridge non-comparable (other batches) | run the smoke on the 3 languages with **all 300 sentences** (see the checklist): per-language G-FVU, bitwise bridge, bitwise old-config checks, and a time sample 9x smaller than the full run |
| J-1 | ISO4 and ISO6 use the same seed base (`iso_base` 0), so the same random directions at different norms | keep (paired comparison); state it in the report |
| J-2 | G-NONE is soft | keep soft; if it fails, the analysis uses the bounds file's `none` for every family and says so |
| J-3 | G-FULL sums the gain over all languages | add a per-language check to the smoke checklist (S-9), not as an abort |
| J-4 | `controls_q1.json` is written before C only when stage E is requested in the same or an earlier invocation | always pass `--stages B E C` (the spec command does) |
| J-5 | Donor caches built after B, Esel a separate stage (documented deviations) | fine; Esel still precedes every restoration |
| J-6 | `full_bos`/`full_L*` delta path not bitwise in rare coordinates | report once; check `sum_resid2` (S-10) |
| J-7 | `none` recomputed in every family file (+37 min) | keep (it is what G-NONE checks); optimise only if time forces it |
| J-8 | Fingerprint does not include node/GPU | recorded per stage now; any cross-node resume must be named in the report |

## What the analysis (WP5, `q1_analysis.py` to be written) gets, with exact keys

- `geometry_{INT4,INT6,FLOOR,ISO4,ISO6}.pt`: per-token float32 [N] columns `n_dx n_dr n_de n_x rel_dx rel_dr rel_de rho_r cos_r_e cos_r_x cos_e_x s_r s_e s_x n_amp n_flip n_on n_off cos_flip_e cos_amp_e phi_flip phi_amp phi_cross dot_re dot_af dot_fe dot_ae cnt_A cnt_on cnt_off cnt_union l0_fp l0_q`; keys `lang sent pos` int16 (lang = index into `languages`); `flip_counts` int32 [n_lang, 2, 16384] ([:,0] = F+ = `cnt_off`, [:,1] = F- = `cnt_on`); `languages`; `state`. This is everything `q1_geometry.aggregate` (STAT_SPECS) and `by_decile` need. No `margin_*` (OPEN-1).
- `fidelity_sent_{FP,INT4,INT6}.pt`: float64 [n_lang, n_sent] `sum_err2 sum_x2 l0_sum sum_xnorm`, int64 `n`, plus `languages`, `state`. Sentence index = position in the eval ids = item index in the restore files. Within-language FVU: FVU_i = sum_err2/sum_x2 (FP), mean |x|_i = sum_xnorm/n, N_i = `ntok` from the items.
- `restore_FP_none.pt`, `restore_INT4_{bounds,codes,span,random,floor,bos,layers,controls}.pt`, `restore_INT6_{bounds,codes,span}.pt`: `func_lm_eval` format (`fa.Run.from_file` loads them) with `items["code|cfg"] = {nll float64 [n], ntok int64 [n]}`. `stats["code|cfg"]` holds `sum_norm_ratio sum_active rows sum_delta2 sum_resid2 sum_dx2 bos_rows sum_bos_delta2` (energy captured = sum_delta2/sum_dx2). `fidelity` is present in FP and in both bounds files. Also `ids`, `languages`, `family`, `spec_sha256`. Config names: `all error full amp flip flip_on flip_off span cospan haar0 haar1 rdict ulp_jitter bos_only full_bos full_L6 full_L18`, and E: `rescue_K64@c rescuectrl{0,1,2}_K64@c rand64_{0,1,2}@c nm64_{0,1,2}@c`. For H-Q1 use one D = `fa.draws(300, 2000, 0)` for all tables; the control families average over draws via `gap_stats.share_table(run, fp, ["nm64_0@{code}", "nm64_1@{code}", "nm64_2@{code}"])`.
- `controls_q1.json` (group, rand64, nm64, language_index = roster index, match sums, sha256), `dev_statistic_q1.pt`, `controls_q1_policy.json`, `span_rank_INT{4,6}.pt`, `gates.json` (incl. G-BRIDGE detail), `meta_q1.json`, `stages.json`, `provenance.json`, `weights_manifest.json`.

## Ada smoke job: what it must check (pass/fail)

Command: as spec 3.9, with NAME `srw-q1-smoke-<date>` (its own `--out`), `--languages eng_Latn hin_Deva khm_Khmr` and **no `--max-sentences`**, `--stages B E C`, without `--optional-int6-restore`, `-t 03:00:00`. Prerequisites first: R-2 (reference names) and R-3 (redeploy).

| id | check | pass | fail means |
|---|---|---|---|
| S-1 | `sacct` state, log head | COMPLETED 0:0; `GPU 0: NVIDIA GeForce RTX 2080 Ti`; no `CUDA initialization` | node problem: rerun elsewhere |
| S-2 | `weights_manifest.json` | method `gptq`; artifact_sha256 `4` = `e595f8af...3ae5`, `6` = `2f6bb0b9...6b58` | 4: abort was correct; 6: record, G-ART6 report-level |
| S-3 | `gates.json`, aborting gates | all of G-DISJ, G-ART:INT4, G-MANIFEST, G-STATE:*, G-SPLIT, G-SPLIT:6, G-SPLIT:18, G-HOOK:12/6/18, G-THR, G-FVU, G-ID, G-ID:INT6, G-FULL, G-DONOR are `true`; G-FVU is `true`, not `null` | stop; a null G-FVU means the references or the sentence count are wrong |
| S-4 | G-ID detail | `max_relative_to_x` < 1e-4 (expected about 1e-6) | the sae-lens decode is not a W_dec + b_dec: the whole code/error split must be redefined |
| S-5 | G-BRIDGE | `ok true`, `bitwise true`, every `max_abs_diff` 0.0 for `FP\|code` and `INT4\|code` | OPEN-8: environment/node differs; use the in-job baselines and say so; do not start J1 before deciding |
| S-6 | bitwise old-config bridge (new; run on the login node) | items `all`, `error`, `full` of `restore_INT4_bounds.pt` equal the old INT4 file's `rescue_all`, `rescue_error`, `rescue_full` bitwise for the 3 languages; E items `rescue_K64@c`, `rescuectrl{0,1,2}_K64@c` equal the old same-named items | the new engine differs from the old one: investigate before J1 |
| S-7 | G-NONE:* | every `G-NONE:INT4_<family>` `true` | nondeterminism: the analysis must use the bounds `none` everywhere; find the cause |
| S-8 | `meta_q1.json`, `stages.json` | `complete true`; stages FP, B, Esel, C_bounds, C_codes, C_floor, C_bos, C_layers, E, C_span, C_random done, in that order (Esel before every C_/E); one host/gpu throughout | resume or crash: read `error` |
| S-9 | `full` per language | rec(full) > 0 for each of the 3 languages; per-language shares of all/error/full equal the old per-language values in `analysis_gptq_rescue/rescue.csv` to 1e-9 (follows from S-5/S-6) | donor or state problem |
| S-10 | `full_bos`, `full_L6`, `full_L18` stats | `sum_resid2` ≤ 1e-6 x `sum_dx2`; `bos_only` `bos_rows` = number of sentences | delta-path rounding larger than expected (J-6) |
| S-11 | geometry files | INT4 rows = sum of `rows` of `fidelity.csv` for the 3 languages; keys unique; `pos` ≥ 1; `flip_counts` [3, 2, 16384] int32 with sums = `cnt_off`/`cnt_on` sums; FLOOR: report median and max `n_dx` (expect 0 or about one ulp) | wrong rows or alignment |
| S-12 | ISO norm match | median of |n_dx(ISO4)/n_dx(INT4) - 1| < 0.05 on matching rows; same for ISO6 | bf16 rounding swallows the ISO perturbation (outlier channels): report the ratio, interpret ISO with care |
| S-13 | `controls_q1.json` | languages = the 3; `language_index` = roster index (eng 0, hin 9, khm 25: check against the roster); 3 rand64 + 3 nm64 lists of 64 distinct ids, disjoint from the group; sha256 = `meta.controls_sha256`; `dev_statistic_q1.pt` split `dev` | selection bug |
| S-14 | `span_rank_INT4.pt` | k ≤ n_union; report median k, median n_union, share dropped | numerical rank tolerance problem |
| S-15 | host RAM | `sacct -o MaxRSS`; extrapolated full peak = MaxRSS + 37 KB x (442,613 - N_smoke) ≤ 36 GB | request `--mem=48G` or trim the FLOOR copies |
| S-16 | GPU memory | `peak_gpu_gb` of every stage ≤ 10 GB (`stages.json`, `gpu_mem.log`) | reduce the projection chunk |
| S-17 | **time** | per stage: seconds x 442,613/N_smoke; sum + 38 min artifacts ≤ 5.4 h. Report seconds per 1k tokens of C_span and C_random separately | R-1: choose resume-in-two-jobs or the Gram/eigh change before J1 |
| S-18 | wandb | offline dir under `<out>/wandb`; `wandb sync` from the login node succeeds; summary has `gates/*`, `sha256/*`, `headline/*`, `complete` | logging policy: the job is not finished until synced |
| S-19 | after `scp` | sha256 of every fetched file = `provenance.json` `output_sha256` | transfer error |
