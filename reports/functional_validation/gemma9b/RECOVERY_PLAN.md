# Gemma-2-9B GPTQ recovery run (amendment A2): plan, budget and stop rules

Written 2026-10-29. Status: **built and tested on a CPU machine; never run on a GPU.** Nothing here is a 9B result.

## Why this exists

The completed Gemma-2-9B run is the **legacy-RTN arm only** (report `verdict.md`, run freeze `legacy_rtn_run_freeze_2026-10-29.json`). The GPTQ arm and the matched-RTN arm, and tier 2 (Phase 1 survival and loss), are **missing**. The user has about **3 Jarvis GPU-hours** left (one RTX PRO 6000, about 210 INR per hour, so about 630 INR). The full three-arm driver needs many more hours; it is not a budget-approved command. The recovery profile runs the one missing piece that matters most for the project's question and fits the budget.

## What the recovery run is

| | |
|---|---|
| arm | GPTQ (calibrated on the frozen Wikipedia pool, `reports/gptq_extension/calibration_freeze.json`) |
| stage | tier 1 = Study G (zero-ablate and scale each language's selective feature group, 27 languages, 300 FLORES sentences, 3 control draws) |
| states | **INT4**; INT6 only if the budget guard allows it after INT4 (`STATES_NEW="4 6"`) |
| reused, not recomputed | the legacy run's Study G files (FP, INT4, ...), its feature groups (`manifest.json`) and its selectivity file: the GPTQ units use the **same groups** as the legacy results (hash-checked against amendment A2) |
| not run | the matched-RTN arm; tier 2 for every arm; legacy re-runs |
| predictions | R0 to R3 in `amendment_A2_gptq_recovery.json` (the text is the docstring block of `scripts/g0/phase1_gemma9b_gptq_report.py`), written before any 9B GPTQ number exists |
| verdict | **the A1 verdict is NOT given**: the report says "GPTQ-only reading" and lists what is not evaluated |

## Budget (output of `python3 scripts/g0/plan_jarvis_budget.py plan --states 4 --budget-hours 3`)

Billed time of the machine, in minutes. **Only the unit passes (1,768 s) are measured** (the completed legacy INT4 job on this card); everything else is an assumption written down in `plan_jarvis_budget.py` (the GPTQ build time is the big unknown: 7, 15 or 35 minutes).

| step | low | mid | high |
|---|---|---|---|
| setup (environment, 37 GB download, unit tests) | 15 | 30 | 60 |
| tokenizer and pool checks | 1 | 2 | 5 |
| smoke (instrument gate on 3 languages, legacy rounding) | 3 | 5 | 10 |
| gate job (builds the GPTQ INT4 weight set twice: build and determinism check) | 17.5 | 34.5 | 76.7 |
| the INT4 unit (model load + one build + the measured passes) | 39 | 47.5 | 68.6 |
| packaging | 1 | 2 | 5 |
| **total (hours)** | **1.28** | **2.02** | **3.75** |

The mid plan fits three hours, the high plan does not. That is why the run is **measured first**: after the gate job the driver re-projects with the **measured** GPTQ build and stops before the unit if the projection is over the budget. An INT6 unit adds about 0.8 hours at the mid estimate and is only attempted if the guard says it fits. The GPTQ smoke (`SMOKE_GPTQ=1`) costs one more build and is off by default: the gate job already builds and checks the same weight set.

## Order of work

On the author's machine (CPU, Ada for the token):
1. Fetch the legacy run's `eq/selectivity.pt` (not among the eight imported files) from the private dataset at the pinned revision (token on Ada, never printed) and check its sha256 against `source.sha256` of `manifest.json` (`622af41f...`).
2. Write amendment A2 once (it refuses to overwrite): `python3 scripts/g0/make_gemma9b_recovery_amendment.py --base-commit <sha> --legacy-analysis <analysis.json of the completed run> --provenance <import_provenance.json>`; commit it. Check: `... --verify` and `... --verify-inputs <dir>`.
3. Bundle (the committed code, the calibration pool, the legacy groups): `bash scripts/g0/make_jarvis_bundle.sh <outdir> --pool-from-ada --legacy-tagging <dir> --verify-python ~/.venvs/anlp-torch/bin/python` (it refuses uncommitted files and files that are not the ones A2 names).

On the Jarvis machine (see `JARVIS_HANDOFF.md`, "Recovery run"): `sha256sum -c SHA256SUMS`, unpack the three tarballs, `PROFILE=gptq-recovery DRY_RUN=1 bash scripts/g0/jarvis_run_all.sh` (prints the plan and this table), then **`PROFILE=gptq-recovery STOP_AFTER=gate9b HF_TOKEN=... bash scripts/g0/jarvis_run_all.sh`**, read the measured build time from `../state/durations.tsv` and the gate log, tell the author, and continue with the same command without `STOP_AFTER` only if the guard says the unit fits. Pause the machine whenever you wait for an answer.

## Stop rules (stop and report, do not work around)

A tokenizer or calibration-pool mismatch; a failed gate; an artifact hash mismatch; legacy groups that are not the ones A2 names; a failed `verify_frozen`; a CUDA or driver error; **the budget guard saying the projection exceeds the budget** (exit 3: nothing more is spent; `BUDGET_OVERRIDE=1` exists for the author to continue knowingly). A failed unit is reported as failed. Never change ratios, languages, sentence counts, states, seeds, thresholds or the pool; a needed change (for example a smaller batch size) is a dated amendment first.

## Analysis after the run (CPU)

```bash
python3 scripts/g0/phase1_gemma9b_gptq_report.py --legacy-g <the completed legacy state directories, one holds func_lm_eval_FP.pt> --gptq-g <out/phase1/g9-lm-gptq-4 [g9-lm-gptq-6]> \
  --manifest <manifest.json of the legacy run> --ratios-json reports/functional_validation/gain_study/calibration/ratios.json --out <dir>
```

It reports R0 (GPTQ satisfies P1 at FP and the dose rule at INT4), R1 (the INT4 amplification is smaller than with legacy RTN: r(GPTQ) <= r(legacy) - 0.3 and below legacy in at least req(20) languages; evaluable only if legacy meets P3b), R2 (only if INT6 ran) and R3 (the per-language difference with a 95 % bootstrap interval, reported with no pass or fail). **What it cannot say:** whether matched RTN would give the same; anything about tier 2; the A1 verdict. Amplified ablation harm does not show that the quantization damage sits in language features.

## Verified and not verified

Verified (CPU): the planner (16 tests), amendment A2 maker and verifier (10), the partial-evidence report (16 tests, 12 of 12 mutants killed, and a control against the pinned A1 module), the driver's recovery profile in dry runs and in a stub rehearsal of the real orchestration (16 tests: one unit, no tagging, GPTQ-only gate, durations recorded, the guard stopping before the unit and before the gate, the override, a resume), the bundle option (5 tests). **Not verified: any real execution**, the GPTQ build time and memory on the 9B model, the cu130 torch wheel with TransformerLens on Blackwell, the gate on the real model, whether the regenerated numbers match; the old legacy run used a separate adapter revision, so the first real steps (smoke, gate) are instrument checks, not a look at results.

## Open decisions for the user

1. Whether to attempt INT6 after INT4 if the guard allows it (default: INT4 only).
2. Whether the branch `gemma9b-confirmation` may be pushed (the bundle does not need a push; default: no push, the commit stays local until the user says).
3. Whether the author fetches `selectivity.pt` through Ada (read-only, small) (default: wait).
