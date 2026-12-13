# Experiment D (GPTQ calibration seeds + matched-L2 weight noise) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce the two extra GPTQ INT4 states (new calibration draws s2, s3) and two norm-matched Gaussian weight-noise states (n0, n1), evaluate all of them with the frozen ablation pipeline, and apply the pre-registered rules S and N.

**Architecture:** Nothing pinned is edited. New pools come from a ~10-line wrapper that sets `gptq_ext.calibration.SALT` and calls the frozen pool builder. Noise states come from a `LazyQuantizer` subclass that builds the GPTQ-v1 artifact (hash-checked against the frozen value), then replaces every target matrix by FP + Gaussian noise of the same per-matrix Frobenius norm. A new sbatch (a copy of the wrap mode of `run_gptq.sbatch`) takes the pool, freeze and wrapper from environment variables. Each state is analysed with the unchanged `srw/run_e1_amplification.run`; a small new module applies rules S and N across states.

**Tech Stack:** Python 3.10, torch (CPU tests; Ada env torch 2.14.1+cu126, do not upgrade), numpy/pandas/scipy, TransformerLens Gemma-2-2B, Slurm on Ada, `hf_artifacts.py`, `g0_wandb`.

**Spec:** `docs/superpowers/plans/2026-12-08-q1-q2-q3-experiment-specs.md` section 9.4 (decision rules, states, gates, prior). Read it first; this plan does not restate the rules.

## Global Constraints

- `instructions.md` section 0 hard rules apply. In particular: no `Co-Authored-By` or AI trailers in commits; never invent numbers; every paper number is a macro with a source comment in `paper/srw/shared/numbers.tex`; papers stay anonymous; GPTQ is the only quantizer.
- Do not edit `scripts/g0/` outside `scripts/g0/srw/`, `scripts/g0/srw_ada/` and `scripts/g0/tests/`. Import pinned modules (`gptq_ext/*`, `phase1_func_run.py`, `run_gptq.sbatch`), never modify them.
- Session lock protocol (`instructions.md` 0b) on branch `srw-work`. A force push may be refused by the harness: then use plain commits plus a final commit that removes `LOCK`, and log the deviation in `progress.md`.
- Ada: at most two of our GPU jobs at once; `-A nlp --exclude=gnode066,gnode068,gnode069,gnode076`; deploy code as a NEW plain-copy snapshot `phase1/repo_srw_<date><letter>` with a `COMMIT` file; never edit a running job's snapshot; never delete on Ada outside our own temporary files without the user's OK. /home2/karma had 2.5 GB free on 2026-12-09: D writes about 15 MB in total, and the pool shards go to the login node's `/tmp` only.
- Every job is logged to wandb (`WANDB_MODE=offline`, `G0_WANDB=1`, synced later from the login node); outputs are uploaded to HF `karma-skz/always-late-artifacts` under `srw/d_<state>_<jobid>/` with `verify`; hashes go into `progress.md` and the report's Provenance section.
- Item files keep the frozen format; the noise job's `INT4` file is the noise state and MUST sit next to a `noise_manifest.json` (see Review Focus 1).
- Local test command (Windows PC; Linux is the same with `python`): `cd scripts/g0 && /c/Users/shard/miniconda3/python.exe -m pytest -q -p no:cacheprovider tests/test_srw_d_*.py`. On Ada (no pytest): `CUDA_VISIBLE_DEVICES= $BASE/env/bin/python -m unittest tests.test_srw_d_pool tests.test_srw_d_noise tests.test_srw_d_analysis`.

## Review Focus

1. **A noise item file mistaken for GPTQ-v1.** The noise job's `weights_manifest.json` (written by the pinned code) names the GPTQ-v1 artifact, but the weights actually applied are the noise. Expected: `d_analysis.load_state(path, kind)` refuses a `kind="noise"` file without `noise_manifest.json`, and refuses a `kind="gptq"` file that has one (test in Task 4).
2. **`calibration.SALT` left patched.** A wrapper exception or a test that imports `gptq_ext.calibration` afterwards must see `gptq-calibration-v1` again. Expected: `d_pool.main` restores it in `finally` (test in Task 1).
3. **bf16 rounding eats the noise.** If noise entries are below W's bf16 resolution, the realised norm drops. Expected: gate G-NORM (ratio in [0.98, 1.02] for every matrix) raises `NormGateError` naming the matrix (test in Task 3 with a matrix whose change is far below its bf16 ulp).
4. **A seed pool equal to v1.** A wrong salt (or the salt patch not taking effect) would silently rebuild v1. Expected: `d_pool` refuses `--salt gptq-calibration-v1`, and the job record shows a pool sha256 different from `543234593913...` (test in Task 1; check in Task 5).
5. **Different sentences or tokens between states.** `run_e1_amplification.build` already checks ids and token counts per language. Expected: `d_analysis.fp_gate` also fails when a language is missing from either table (test in Task 4).

---

### Task 1: Seed calibration pools (`d_pool`)

**Files:**
- Create: `scripts/g0/srw/d_pool.py`
- Test: `scripts/g0/tests/test_srw_d_pool.py`
- Output (Task 1 run): `reports/gptq_extension/calibration_freeze_s2.json`, `calibration_freeze_s3.json` (repo); token files `$BASE/gptq/calibration_s2/`, `$BASE/gptq/calibration_s3/` (Ada only, about 1.7 MB each; also uploaded to HF in Task 6)

**Interfaces:**
- Produces: `main(argv: list[str] | None = None) -> None` (own flag `--salt`, rest passed to `gptq_ext.calibration.main`); `passage_overlap(freeze_a: dict, freeze_b: dict) -> dict[str, float]` (per language, Jaccard of `article_id` sets of `languages[code]["passages"]`).

- [ ] **Step 1: Write the failing tests**

```python
def test_main_sets_salt_and_restores_it(self):      # monkeypatch calibration.main with a stub recording calibration.SALT
    d_pool.main(["--salt", "gptq-calibration-v1-seed2", "--freeze-out", "x.json"], _main=stub)
    assert seen == ["gptq-calibration-v1-seed2"] and calibration.SALT == "gptq-calibration-v1"
def test_salt_restored_after_exception(self):        # stub raises RuntimeError; SALT is v1 afterwards
def test_refuses_v1_salt_and_missing_salt(self):     # SystemExit for "--salt gptq-calibration-v1" and for no --salt
def test_passage_overlap(self):
    a = {"languages": {"eng_Latn": {"passages": [{"article_id": "1"}, {"article_id": "2"}]}}}
    b = {"languages": {"eng_Latn": {"passages": [{"article_id": "2"}, {"article_id": "3"}]}}}
    assert d_pool.passage_overlap(a, b) == {"eng_Latn": 1 / 3}
```

- [ ] **Step 2: Run them, expect FAIL** (`ModuleNotFoundError: srw.d_pool`).
- [ ] **Step 3: Implement `main(argv=None, _main=None)` and `passage_overlap`** in `srw/d_pool.py`: parse `--salt` with `parse_known_args`, set `gptq_ext.calibration.SALT`, call `(_main or calibration.main)(rest)`, restore in `finally`. The frozen `main` reads `SALT` from module globals at call time, so it records the new salt in `parameters.salt`.
- [ ] **Step 4: Run the tests, expect PASS.**
- [ ] **Step 5: Smoke on Ada, login node, one language (the largest shard first, to check the 2 GB login-node memory limit):** deploy a snapshot with the new file, then `cd $SNAP/scripts/g0 && HF_HOME=$BASE/hf_cache $BASE/env/bin/python -m srw.d_pool --salt gptq-calibration-v1-seed2 --languages eng_Latn --download --shards-dir /tmp/karma_shards --flores-root $BASE/phase1/data/flores200_dataset --text-dir /tmp/karma_pool_smoke --freeze-out /tmp/karma_pool_smoke/freeze.json --external-freeze $SNAP/reports/intervention_transfer/freeze_external.json --commit <COMMIT>`. Expected: `eng_Latn tokens 8192 ... complete`. If the login node OOM-kills it, run the same command under `setsid nohup` on a CPU job only if that node has internet; otherwise stop and report (no fallback is pre-approved).
- [ ] **Step 6: Full builds** for `seed2` and `seed3` (`--download`, text dirs `$BASE/gptq/calibration_s2|s3`, freeze into the snapshot's `reports/gptq_extension/`), started with `setsid nohup ... &` and polled. Check: `complete: true`, total 221,184 tokens, `pool_sha256` differs from v1 and between s2 and s3. Copy both freezes into the repo and write `out/srw/d_seeds_noise/pool_overlap.csv` from `passage_overlap(v1, s2)` and `(v1, s3)`.
- [ ] **Step 7: Commit** (`git add scripts/g0/srw/d_pool.py scripts/g0/tests/test_srw_d_pool.py reports/gptq_extension/calibration_freeze_s*.json out/srw/d_seeds_noise/pool_overlap.csv`; amend into the session commit or a plain commit, see Global Constraints).

### Task 2: Alternate-pool sbatch and seed freezes

**Files:**
- Create: `scripts/g0/srw_ada/run_gptq_alt.sbatch`
- Create: `reports/gptq_extension/artifact_hashes_s2.json`, `artifact_hashes_s3.json`
- Test: `scripts/g0/tests/test_srw_d_pool.py` (one more test, see Step 1)

**Interfaces:**
- Produces: sbatch `run_gptq_alt.sbatch <name> -- <entry args>` with env `REPO` (snapshot), `CAL_FREEZE` (default `$REPO/reports/gptq_extension/calibration_freeze.json`), `CAL_TEXT` (default `$BASE/gptq/calibration`), `GPTQ_FREEZE` (default `$REPO/reports/gptq_extension/artifact_hashes.json`), `RECORD` (1 adds `--record-weights-hashes`), `WRAPPER` (`gptq_ext/run_with_weights.py --entry phase1_func_run:main --weights gptq`, default, or `srw/d_run.py --entry phase1_func_run:main --weights gptq --noise-seed <k>`), `DRYRUN` (1 prints the final python command and exits 0).
- Produces: `artifact_hashes_s<k>.json` = `{"calibration": {"freeze_file_sha256": <sha256 of calibration_freeze_s<k>.json>, "pool_sha256": <its pool_sha256>}, "artifact_sha256": {}}`. After the full job, `artifact_sha256.gptq."4"` is filled in from that job's `weights_manifest.json`.

- [ ] **Step 1: Write the failing test** `test_seed_freezes_bind_their_pool`: for k in (2, 3), `artifact_hashes_s<k>.json`'s `calibration.freeze_file_sha256` equals the sha256 of the bytes of `calibration_freeze_s<k>.json`, and `pool_sha256` equals that freeze's `pool_sha256`.
- [ ] **Step 2: Run, expect FAIL** (files missing).
- [ ] **Step 3: Write both freeze files**, and the sbatch as a copy of `run_gptq.sbatch` lines 1-34 (SBATCH header, environment, GPU checks, placeholder substitution), with `CAL` built from the env variables above and the wrap branch running `$BASE/env/bin/python $WRAPPER $CAL -- "${REST[@]}"`. Keep `-t 04:00:00 --mem=40G -c 6`.
- [ ] **Step 4: Run the test (PASS), then `bash -n scripts/g0/srw_ada/run_gptq_alt.sbatch`** (no output), then on Ada `DRYRUN=1 REPO=$SNAP CAL_FREEZE=... bash $SNAP/scripts/g0/srw_ada/run_gptq_alt.sbatch dry -- --out {OUT} --precisions 4`. Expected: one printed line containing `--calibration-freeze <...>_s2.json --calibration-text $BASE/gptq/calibration_s2 --gptq-freeze <...>_s2.json` and the substituted `--out`.
- [ ] **Step 5: Commit.**

### Task 3: Norm-matched noise state (`d_noise`, `d_run`)

**Files:**
- Create: `scripts/g0/srw/d_noise.py`, `scripts/g0/srw/d_run.py`
- Test: `scripts/g0/tests/test_srw_d_noise.py`

**Interfaces:**
- Consumes: `gptq_ext.states.LazyQuantizer` (subclass; `_build`, `artifacts`, `env["original_state_cpu"]`), `gptq_ext.states.add_weights_args`, `gptq_ext.run_with_weights.split_argv/out_dir_of/bits_hint`, `gptq_ext.artifact.artifact_sha256`.
- Produces:
  - `noise_artifact(original: dict[str, Tensor], gptq: dict[str, Tensor], seed: int, lo: float = 0.98, hi: float = 1.02) -> tuple[dict[str, Tensor], dict]`: for every name in `gptq`, `N ~ N(0, 1)` in float32 from `torch.Generator().manual_seed(seed * 1_000_003 + int(sha256(name)[:8], 16) % 1_000_003)`, scaled to `||gptq[name].float() - original[name].float()||_F`, result `(original.float() + N).to(original.dtype)`. Report `{"seed", "per_matrix": {name: {"target_norm", "realised_norm", "ratio"}}, "ratio_min", "ratio_max", "noise_artifact_sha256"}`. Raises `NormGateError(name, ratio)` outside `[lo, hi]`.
  - `class NoiseQuantizer(LazyQuantizer)` with an extra constructor argument `seed: int`. `_have(model, bits)` accepts only `bits == 4` (else `ValueError`), builds the GPTQ-v1 artifact via the parent (hash-checked by the frozen freeze), then returns and caches `noise_artifact(original_state_cpu, gptq, seed)[0]`, and writes `noise_manifest.json` (the report plus `"gptq_v1_sha256"`) into `out_dir`.
  - `d_run.main(argv: list[str] | None = None)`: same CLI as `run_with_weights.main` plus `--noise-seed INT` (required; this wrapper exists only for noise). It patches `their_code.build_namespace` exactly like `run_with_weights.patch_loader`, but with `NoiseQuantizer`, then calls the entry point with its own arguments.

- [ ] **Step 1: Write the failing tests** (toy tensors, CPU):

```python
def test_norm_matched_per_matrix(self):     # 3 bf16 matrices of different scale; ratio in [0.98, 1.02] for each; report keys present
def test_deterministic_and_seed_dependent(self):  # same seed -> identical tensors and sha256; seed 0 vs 1 differ
def test_matrices_get_independent_noise(self):    # two names, identical inputs -> different noise
def test_noise_is_not_the_gptq_change(self):      # |cos(noise_delta, gptq_delta)| < 0.1 on a 256x256 matrix
def test_norm_gate_raises_when_bf16_eats_the_noise(self):  # W = 1000.0 everywhere (bf16), gptq = W + 1e-3 -> NormGateError
def test_quantizer_refuses_other_bits_and_writes_manifest(self):  # NoiseQuantizer with a stub parent build (monkeypatched _build filling self.artifacts[4]); bits=6 -> ValueError; bits=4 -> noise_manifest.json with gptq_v1_sha256
def test_d_run_requires_noise_seed(self):          # SystemExit without --noise-seed
```

- [ ] **Step 2: Run, expect FAIL** (`ModuleNotFoundError`).
- [ ] **Step 3: Implement `srw/d_noise.py` and `srw/d_run.py`** with the signatures above. In `NoiseQuantizer._have`, keep the GPTQ tensors and the noise tensors in separate dicts, so the parent's cache stays GPTQ-v1.
- [ ] **Step 4: Run the tests, expect PASS;** then run the whole local `test_srw_*` suite: no new failures (3 known Windows-only failures, see `progress.md` 2026-12-09).
- [ ] **Step 5: Commit.**

### Task 4: Cross-state analysis (`d_analysis`)

**Files:**
- Create: `scripts/g0/srw/d_analysis.py`
- Test: `scripts/g0/tests/test_srw_d_analysis.py`

**Interfaces:**
- Consumes: `srw.e1_amplification.pct_ci`; per-state outputs of `srw.run_e1_amplification.run(fp_path, q_path, out_dir, n_boot=10000, n_null=2000, n_split=250, seed=0, qlabel=<state>)`, i.e. `<out_dir>/language_level.csv` (columns as the existing `out/srw/e1_amplification/gptq_int4/language_level.csv`) and the aggregate table with the `median_dE` row (`point`, `lang_lo`, `lang_hi`). The implementer reads the file name from `run`.
- Produces:
  - `load_state(path: Path, kind: Literal["gptq", "noise"]) -> dict`: `torch.load` of an item file plus the Review-Focus-1 check.
  - `fp_gate(new: pd.DataFrame, e1: pd.DataFrame, tol: float = 1e-6) -> dict`: `{"passed", "max_abs_diff", "missing"}` over the `E_fp` of all languages.
  - `seed_pass(agg: pd.DataFrame) -> bool`: `median_dE` point > 0 and `lang_lo` > 0.
  - `rule_s(aggs: dict[str, pd.DataFrame]) -> dict`: `{"per_seed": {state: bool}, "verdict": "direction replicates" | "no stable direction"}` over the keys `GPTQ-s2`, `GPTQ-s3`.
  - `rule_n(gptq_tabs: dict[str, pd.DataFrame], noise_tab: pd.DataFrame, n_boot: int = 10000, seed: int = 0) -> dict`: language-cluster bootstrap of `median(Delta)` and `median(dE_noise)` as in spec 9.4, checked in order → `{"median_delta", "delta_ci", "median_dE_noise", "noise_ci", "verdict": "GPTQ-specific" | "generic perturbation" | "inconclusive"}`.
  - `descriptives(gptq_tabs, noise_tabs) -> dict`: pairwise Spearman of dE, same-sign count, Holm-negative status of eng/por/sun per state, median gap per state.
  - `write_report_tables(result: dict, out_dir: Path) -> None`: `rule_s.json`, `rule_n.json` (n0 primary, n1 replication), `descriptives.json`, `states_dE.csv` (language × state dE).

- [ ] **Step 1: Write the failing tests** with synthetic language tables (27 languages):

```python
def test_rule_s_both_pass(self):          # aggs with median_dE point 0.02, lang_lo 0.005 for both -> "direction replicates"
def test_rule_s_one_fails(self):          # s3 lang_lo -0.001 -> "no stable direction", per_seed {"GPTQ-s2": True, "GPTQ-s3": False}
def test_rule_n_gptq_specific(self):      # dE_gptq = 0.03 + small noise, dE_noise = 0.0 + small noise -> "GPTQ-specific"
def test_rule_n_generic(self):            # dE_gptq ~ dE_noise ~ 0.03 -> "generic perturbation"
def test_rule_n_noise_larger_is_generic(self):  # dE_noise = 0.08 > dE_gptq = 0.03 -> delta CI below 0, noise CI above 0 -> "generic perturbation"
def test_rule_n_inconclusive(self):       # both ~ 0 with spread -> "inconclusive"
def test_fp_gate_exact_and_missing(self): # identical E_fp -> passed, max_abs_diff 0.0; one language dropped -> passed False, missing ["yor_Latn"]
def test_load_state_kind_checks(self):    # tmp dir with/without noise_manifest.json; wrong kind raises ValueError
def test_rule_n_uses_mean_of_available_gptq_states(self):  # 3 GPTQ tables with per-language dE 0.0/0.03/0.06 -> Delta computed from 0.03
```

- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement** (language-cluster bootstrap: resample the 27 languages with replacement, `np.random.default_rng(seed + 1)`, as `e1_amplification.aggregate` does for `lang`).
- [ ] **Step 4: Run the tests, expect PASS.**
- [ ] **Step 5: Commit.**

### Task 5: Deploy and smoke on Ada

**Files:** none in the repo (snapshot `phase1/repo_srw_<date><letter>`; log lines go to `progress.md` in Task 7).

- [ ] **Step 1: Deploy** a new snapshot = tar copy of the latest snapshot (`repo_srw_20261208h`) plus every new or changed file of Tasks 1-4 (LF line endings; compare sha256 of the deployed files with the local git blobs). Write `COMMIT` = `<HEAD>+plain-copy-uncommitted-srw-<date><letter>`. Run the three D test modules on Ada with `unittest`: all OK.
- [ ] **Step 2: GPTQ-s2 smoke:** `sbatch -A nlp --exclude=gnode066,gnode068,gnode069,gnode076 -t 01:30:00 --export=ALL,REPO=$SNAP,RECORD=1,CAL_FREEZE=$SNAP/reports/gptq_extension/calibration_freeze_s2.json,CAL_TEXT=$BASE/gptq/calibration_s2,GPTQ_FREEZE=$SNAP/reports/gptq_extension/artifact_hashes_s2.json,WANDB_MODE=offline,G0_WANDB=1 $SNAP/scripts/g0/srw_ada/run_gptq_alt.sbatch srw-d-s2-smoke-<date> -- --out {OUT} --flores-root {BASE}/phase1/data --selectivity {BASE}/out/phase1/p1-mask/eq/selectivity.pt --manifest {REPO}/reports/functional_validation/groups_manifest.json --split eval --n-eval 300 --max-sentences 8 --preset floor --panel eng_Latn hin_Deva --off-target-label K64 --commit {COMMIT} --precisions FP 4`. Expected: COMPLETED 0:0, the 4 frozen gates true, `weights_manifest.json` with `pool_sha256` = the s2 freeze's value and an artifact sha256 that is NOT `e595f8af...`.
- [ ] **Step 3: NOISE4-n0 smoke:** the same command with `GPTQ_FREEZE=$SNAP/reports/gptq_extension/artifact_hashes.json` (the v1 pool and freeze, defaults), `WRAPPER="srw/d_run.py --entry phase1_func_run:main --weights gptq --noise-seed 0"`, `--precisions 4`, and name `srw-d-n0-smoke-<date>`. Expected: COMPLETED 0:0, GPTQ-v1 hash check passed (`e595f8af...` in `weights_manifest.json`), `noise_manifest.json` with `ratio_min >= 0.98`, `ratio_max <= 1.02`.
- [ ] **Step 4: Check the two smokes' item files open with `load_state(..., "gptq")` and `load_state(..., "noise")`.**

### Task 6: Full jobs, fetch and archive

- [ ] **Step 1: Submit J6a (GPTQ-s2, `--precisions FP 4`) and J6b (GPTQ-s3, `--precisions 4`)** with the Task 5 Step 2 command (no `--max-sentences`, `-t 03:00:00`, s3 variables for J6b). Wait on the Ada side (`while squeue -h -j <id> | grep -q .; do sleep 30; done`) in a background command; if the VPN drops, relaunch the user's OpenVPN Connect shortcut (`--connect-shortcut=1722912962605`).
- [ ] **Step 2: When both finish, submit J6c (NOISE4-n0) and J6d (NOISE4-n1)** with the Task 5 Step 3 command (`-t 02:00:00`, seeds 0 and 1).
- [ ] **Step 3: Per job:** check COMPLETED 0:0 and the gates; copy `logs/gptq-<id>.out` into the job dir; write `SHA256SUMS`; fetch with `ssh ... tar` into `C:/Users/shard/transfer_runs/<job-name>-<id>` (outside the repo); `sha256sum -c`; copy the small metadata into `out/srw/job_meta/<job-name>-<id>/`; fill `artifact_sha256.gptq."4"` of `artifact_hashes_s2|s3.json` from J6a/J6b's `weights_manifest.json`.
- [ ] **Step 4: Archive:** for each job, an HF spec `reports/g0/hf_spec_srw_d_<state>.json` (include `*.pt *.json *.log *.txt SHA256SUMS`, exclude `wandb/*`; for J6a/J6b also the pool token dir `gptq/calibration_s<k>`), then `hf_artifacts.py upload` and `verify` with `--manifest-name srw/d_<state>_<id>/MANIFEST.sha256 --no-card`. Then `wandb sync` of each offline run from the login node (token from `~/ANLP/always-late/.env`, never printed). Record the HF commit, the manifest sha256 and the wandb ids.

### Task 7: Analysis, report, papers

**Files:**
- Create: `out/srw/d_seeds_noise/` (per-state `run_e1_amplification` outputs in `gptq_s2/`, `gptq_s3/`, `noise_n0/`, `noise_n1/`; the `d_analysis` tables; `report.md`)
- Modify: `paper/srw/shared/numbers.tex`, `paper/srw/naacl-long/main.tex`, `paper/srw/eacl-short/main.tex` (only as rules S and N dictate), `out/srw/headline_findings.md` (dated UPDATE on H2), `progress.md`

- [ ] **Step 1: Per state run `run_e1_amplification.run`** with the J6a FP file as `fp_path`. Also run it for GPTQ-v1 with the E1 INT4 file from HF (`runs/gptq-extension/stage3_f5_gain/gptq-func-eval-int4/func_lm_eval_INT4.pt`), so all GPTQ states share one FP file. Check `fp_gate` against E1's `language_level.csv`: it must pass, or stop and report without a verdict.
- [ ] **Step 2: Run `d_analysis`** (`rule_s`, `rule_n` for n0 and n1, `descriptives`, `write_report_tables`).
- [ ] **Step 3: Write `out/srw/d_seeds_noise/report.md`:** verdicts first (S, N, n1 agreement, the prior and whether it held), then tables (per-state median dE with CIs; Delta; gaps; pool overlap), then "What these CIs do not cover" (spec 9.4), then Provenance (job ids, item-file sha256s, HF commits and manifest sha256s, wandb ids, snapshot COMMIT, pool sha256s).
- [ ] **Step 4: Papers, as the rules dictate:** new macros with source comments (`\dSeedTwoMedianDE`, `\dSeedThreeMedianDE` and their `Lo`/`Hi`, `\dNoiseMedianDE` and its `Lo`/`Hi`, `\dDeltaMedian` and its `Lo`/`Hi`). Rule S "no stable direction": apply the demotion in spec 9.4 in both papers. Rule N "generic perturbation": reword the rise sentence(s) to "4-bit weight perturbation" (or "under GPTQ, as under norm-matched Gaussian weight noise"). "GPTQ-specific" or "inconclusive": add one sentence with the numbers. Remove the "no matched weight-noise control" and "one GPTQ artifact" hedges wherever D now covers them. Rebuild both papers where LaTeX exists (`bash paper/srw/build.sh naacl-long|eacl-short`, then `check_anon.sh` and `check_pending.sh`); otherwise say so in the NEXT line.
- [ ] **Step 5: `progress.md` entry** (jobs, gates, verdicts, hashes, deviations, NEXT); release the lock; push.
