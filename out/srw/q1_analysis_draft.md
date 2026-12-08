# Q1 analysis draft (job 120402, full run): can an SAE localize GPTQ damage at layer 12?

**ERRATA APPLIED 2026-12-08 (corrections 1-6 of `q1_opus_verdict.md`; marked `[ERRATUM n]`). This draft is superseded by `q1_report.md` (verdict first); the report is the file to cite.**

DRAFT, written by the analysis agent from the fetched job `transfer_runs/srw-q1-full-120402` (all gates ok, `meta_q1.json` complete). Pre-registered results (spec `docs/superpowers/plans/2026-12-08-q1-q2-q3-experiment-specs.md` section 3.1, rules hash `41933ca3...`) are in Part I; exploratory results (spec section 9 sensitivity analyses and post-hoc looks) are in Part II and are never used to change a Part I verdict. No paper file, macro or number has been edited. Every number names its source file (all under `out/srw/` unless stated). One GPTQ calibration seed, one SAE, layer 12, Gemma-2-2B, FLORES devtest 27 x 300 sentences; BOS never edited or scored.

## Verdict first

1. **B (geometry): CONFIRMED.** Macro median cos(dr, de) = -0.413 at INT4 (two-stage CI -0.431 to -0.401) and -0.732 at INT6 (-0.743 to -0.721); both upper bounds are below the thresholds -0.3 and -0.5. Median rho_r = |dr|/|dx| is 0.80 at INT4 and 1.27 at INT6 (>1 as predicted for INT6).
2. **But the matched-norm isotropic control gives the same anti-alignment (ISO outcome: "similar").** ISO4 cos = -0.442, ISO6 -0.698; INT - ISO is +0.029 (CI 0.019 to 0.033) at INT4 and -0.035 (-0.044 to -0.032) at INT6, both inside the pre-registered 0.1 band. So the code-versus-error cancellation is a property of this SAE under any perturbation of this size, not specific to GPTQ (spec outcome-table wording: "a property of the SAE under any small perturbation of this size, not specific to GPTQ"; see the caveat on C below).
3. **C (restoration): the pre-registered "span-strong" rule is NOT met, by a hair; the outcome is "intermediate", a row the outcome table does not list.** Share(span) = 0.2515 (sentence-position CI 0.243 to 0.260): the point value passes the 0.25 prediction P3, but the lower CI bound is below 0.25 and the upper bound above 0.15, so neither C-span-strong nor C-span-weak applies. The contrasts are large and survive Holm: span - haar0 = +0.219, span - rdict = +0.195 (ratios 7.7 and 4.4). Exploratory reading (Part II.A): the span advantage over random subspaces is almost exactly proportional to the energy of dx it contains (share per unit energy: span 0.99, rdict 1.02, haar0 0.71), so the data do not show that loss damage is concentrated in the span beyond its energy share.
4. **E (controls): P-E is NOT met as a point prediction.** group - nm64 = +0.0116 (CI 0.0083 to 0.0147), above the 0.01 margin by 0.0016; the pre-registered rule label is "language features carry more damage than equally large non-language restorations" (group 0.0197 vs nm64 0.0081). The group is above rand64 (+0.0174). After excluding nm64 draws that contain the flagged dense features (Part II.B, exploratory) the contrast is +0.0060 to +0.0063 (CI 0.003 to 0.009) on 22 languages, which is positive but below the 0.01 margin; the "carry more" label is therefore fragile (margin-level); [ERRATUM 5] the language-cluster CI of the all-27 contrast is [0.003, 0.024] (excludes 0, but wide and containing the margin) and that of the 22-language clean contrast [-0.0003, 0.0144] includes 0, so even the direction is not established across languages.
5. **Within-language FVU test (pre-registered): "not separated".** FVU alone: beta 0.00105 (CI -0.00004 to 0.00221); with log N and mean |x|: FVU +0.00825 (0.0063 to 0.0103) but log N -0.00740 (-0.0094 to -0.0053). The rule needs the CI above 0 in both models: it fails in the alone model. The claim "SAE reconstruction quality drives the non-additivity" is not supported.
6. **Non-additivity is large and real** (descriptive, same draws): full - all - error = +0.350 (0.342 to 0.359); full - span - cospan = -0.087; all - amp - flip = -0.088. All = +0.108, error = -0.044, full = +0.414 reproduce the old 10.8 / -4.4 / 41.4 % (bridge ok, differences below 0.0004).

What changes for the paper (suggestion only, for the coordinator): the strong mechanism sentence ("JumpReLU codes overreact to GPTQ's perturbation") is not licensed because (a) ISO is similar, (b) rho_r < 1 at INT4. The licensed content is: anti-alignment of code change and error change is large and generic; the active-feature span holds 25 % of the loss gap (CI straddles the 0.25 bar) and about 25 % of the perturbation energy; flips dominate the code change; and the whole-residual patch (41 %) is far above the SAE code patch (11 %) and error patch (-4 %).

## NAMING TRAP (read before quoting any flip number)

`q1_geometry` (and `geometry_*.pt`, `flips_by_language.csv`): **`n_on`/`cnt_on` = F- = features OFF in FP and switched ON by quantization; `n_off`/`cnt_off` = F+ = features ON in FP and switched OFF by quantization** (code: `q1_geometry.py` comment "cnt_off = |F+|, cnt_on = |F-|"; verified by the data check `flip_counts_match_token_counts` in `q1_geometry/sign_convention.json`, all true). `flip_counts[lang, 0, f]` = F+ (switched off), `[lang, 1, f]` = F- (switched on).
`q1_deltas` restoration configs use the OPPOSITE words: **`flip_on` = F+ (active in FP, off in quantized; "restoring switches it on") and `flip_off` = F- (off in FP, on in quantized; "restoring removes it")** (`q1_deltas.py` l.24-27). So restoration `flip_on` (share 0.0476) restores the features that geometry calls `*_off`, and `flip_off` (0.0196) removes the features geometry calls `*_on`. In this draft I write F+/F- explicitly wherever possible.

---

# Part I. Pre-registered results

## I.1 Gates, bridge, provenance (source: `q1_restoration/gates.csv`, `bridge_check.csv`, `none_check.csv`, `q1_geometry/sign_convention.json`, `q1_restoration/sign_convention.json`, job `gates.json`, `meta_q1.json`)
- All 27 gates ok (abort gates: G-DISJ, G-ART:INT4, G-MANIFEST, G-STATE (restore, INT4, INT6), G-SPLIT 12/6/18, G-HOOK 12/6/18, G-THR, G-FVU (max relative diff 0.0), G-ID (max 3.8e-7 relative; INT6 3.1e-7), G-FULL, G-DONOR; soft: G-ART:INT6 (hash equals the frozen 2f6bb0b9...), G-BRIDGE (bitwise, batching identical to old jobs), G-NONE for all 7 family files).
- Bridge, macro INT4 shares (`bridge_check.csv`): all 0.1076 (target 0.108), error -0.0441 (-0.044), full 0.4136 (0.414); all within 0.002; `none` NLL identical across all 8 family files.
- Sign checks pass: gap positive (mean gap 0.1296 nats/token, range 0.066 to 0.192 over languages), `full` recovers (macro rec 0.0537), share = rec/gap exactly.
- Meta: job 120402, host gnode046, 35055 s, peak GPU 9.87 GB, spec sha256 recorded in the job `a78b6f0def023968...` (the spec file on disk now hashes to `2126436ac549bfd4...`). [ERRATUM 3] VERIFIED: sha256 of the first 71,691 bytes of the current spec file (the text up to, excluding, the blank line before the heading `## 9. Pre-declared sensitivity analyses added after Q2`) is `a78b6f0def02...`, equal to the job's recorded hash; so the job ran on the spec exactly as it stood minus section 9, which was added after submission (recomputed 2026-12-08 with `head -c`/hashlib on `docs/superpowers/plans/2026-12-08-q1-q2-q3-experiment-specs.md`).
- NOT run: INT6 restoration (`--optional-int6-restore` was not in the job; no `restore_INT6_*.pt`), so INT6 appears only in geometry. FLOOR: see I.2.

## I.2 B: geometry (source: `q1_geometry/geometry_macro.csv`, `iso_vs_int.csv`, `summary.json`; macro = median over the 27 languages of per-language medians; CI = two-stage cluster bootstrap B = 2000, seed 2; 442,613 valid tokens per state)

| quantity | INT4 | ISO4 | INT6 | ISO6 |
|---|---|---|---|---|
| cos(dr, de), macro median | -0.413 [-0.431, -0.401] | -0.442 [-0.453, -0.430] | -0.732 [-0.743, -0.721] | -0.698 [-0.703, -0.686] |
| cos(dr, de), token-pooled | -0.406 [-0.418, -0.391] | -0.445 [-0.453, -0.433] | -0.731 [-0.742, -0.720] | -0.700 [-0.706, -0.689] |
| rho_r = |dr|/|dx|, macro median | 0.802 [0.789, 0.819] | 0.639 [0.627, 0.663] | 1.273 [1.244, 1.308] | 1.047 [1.024, 1.069] |
| phi_flip (flip share of |dr|^2), token-pooled | 0.756 [0.751, 0.762] | 0.886 [0.883, 0.891] | 0.885 [0.883, 0.889] | 0.955 [0.953, 0.957] |
| phi_flip, macro median | 0.783 [0.776, 0.790] | 0.895 | 0.898 [0.896, 0.903] | 0.957 |
| cos(dr_flip, de) macro | -0.457 [-0.473, -0.442] | -0.447 | -0.768 [-0.777, -0.757] | -0.708 |
| cos(dr_amp, de) macro | -0.031 [-0.033, -0.029] | -0.066 | -0.021 [-0.022, -0.020] | -0.049 |
| |dr|^2/|dx|^2 (s_r, pooled) | 0.669 [0.640, 0.679] | 0.431 | 1.660 [1.578, 1.725] | 1.119 |
| |de|^2/|dx|^2 (s_e, pooled) | 0.993 [0.983, 1.004] | 1.210 | 2.009 [1.949, 2.080] | 1.946 |
| median |dx|/|x| | 0.241 | 0.241 | 0.059 | 0.059 |

Paired INT - ISO difference of macro median cos(dr, de) (`iso_vs_int.csv`): INT4 +0.029 [0.019, 0.033]; INT6 -0.035 [-0.044, -0.032] (pooled version: +0.039 [0.035, 0.045]; -0.031 [-0.037, -0.028]).

FLOOR (`geometry_FLOOR.pt`, batching 7 / no token cap): |dx| = 0 on every one of the 442,613 tokens (macro `rel_dx` = 0.0); i.e. FP residuals are bitwise independent of the batching, the numerical floor is exactly zero and no angle is defined (all rows excluded). Not a failure; it means G-BRIDGE-level determinism holds for the lower stack too.

Predictions (source: `q1_decision/decision.json`, `predictions`):

| prediction | threshold | value | result |
|---|---|---|---|
| P1 cos INT4 | < -0.3 | -0.413 | met |
| P1 cos INT6 | < -0.5 | -0.732 | met |
| P1 rho_r INT6 | > 1 | 1.273 | met |
| P2 phi_flip INT6 (pooled) | >= 0.50 | 0.885 | met |
| P2 phi_flip INT4 (pooled) | >= 0.35 | 0.756 | met |
| P2 cos(dr_flip, de) < cos(dr_amp, de) | both states | INT4 -0.457 vs -0.031; INT6 -0.768 vs -0.021 | met |
| P-ISO | INT - ISO within 0.1 | +0.029, -0.035 | met (ISO "similar": no prior direction) |

Decision rule B: **confirm** (CI upper bounds -0.401 < -0.3 and -0.721 < -0.5). ISO outcome: **similar** at both states.

## I.3 C: restoration (INT4 only; source `q1_restoration/restoration_macro.csv`, `contrasts.csv`, `interactions.csv`, `summary.json`; share = macro over 27 languages of rec/gap; CI = sentence-position bootstrap B = 2000, seed 0, draws shared by all tables; "cl" = language-cluster CI)

| config | what it patches | share | sentence CI | language-cluster CI | rec (nats/token) |
|---|---|---|---|---|---|
| all | dr (all code changes) | 0.1076 | [0.094, 0.119] | [0.077, 0.134] | 0.0150 |
| error | de | -0.0441 | [-0.056, -0.033] | [-0.067, -0.021] | -0.0056 |
| full | dx (whole residual) | 0.4136 | [0.402, 0.424] | [0.384, 0.443] | 0.0537 |
| amp | dr_amp | 0.1418 | [0.136, 0.147] | [0.130, 0.154] | 0.0187 |
| flip | dr_flip (F+ and F-) | 0.0538 | [0.043, 0.063] | [0.026, 0.080] | 0.0078 |
| flip_on (= F+ restored, see NAMING TRAP) | | 0.0476 | [0.040, 0.054] | [0.031, 0.063] | 0.0069 |
| flip_off (= F- removed) | | 0.0196 | [0.013, 0.026] | [0.003, 0.036] | 0.0028 |
| span | P_S dx | 0.2515 | [0.243, 0.260] | [0.233, 0.270] | 0.0329 |
| cospan | dx - P_S dx | 0.2493 | [0.241, 0.257] | [0.231, 0.267] | 0.0321 |
| haar0 | rank-matched Haar subspace | 0.0328 | [0.031, 0.035] | [0.030, 0.035] | 0.0043 |
| haar1 | | 0.0346 | [0.033, 0.037] | [0.031, 0.039] | 0.0044 |
| rdict | rank-matched random dictionary subspace | 0.0569 | [0.054, 0.060] | [0.052, 0.061] | 0.0075 |

Span rank: mean k_t = 91.56 of d = 2304 (3.97 %), range 6 to 251 (sample of 4096 tokens). [ERRATUM 6] Not in any repo CSV; sourced from the job file `transfer_runs/srw-q1-full-120402/span_rank_INT4.pt` (keys `k`, `n_union`; sha256 `4a8b75a77e70...`, matches `ada_sha256.txt`); recomputed 2026-12-08 from the tensor: mean 91.562, min 6, max 251, n = 4096, `k == n_union` for every token (no dropped columns).

Holm family H-Q1 (7 contrasts; `contrasts.csv`; the smallest possible bootstrap p with B = 2000 is 0.0010, so all p = 0.0010 and p_Holm = 0.0070):

| contrast | point | 95 % CI | p_Holm | reject |
|---|---|---|---|---|
| span - all | +0.1438 | [0.137, 0.151] | 0.007 | yes |
| span - haar0 | +0.2187 | [0.210, 0.226] | 0.007 | yes |
| span - rdict | +0.1946 | [0.187, 0.202] | 0.007 | yes |
| amp - all | +0.0341 | [0.025, 0.045] | 0.007 | yes |
| group - mean(nm64) | +0.0116 | [0.0083, 0.0147] | 0.007 | yes |
| group - mean(rand64) | +0.0174 | [0.0142, 0.0206] | 0.007 | yes |
| group - mean(act) | +0.0089 | [0.0054, 0.0123] | 0.007 | yes |

Decision rule C: span lower CI bound 0.2432 < 0.25, so **not span-strong** (the other two conditions hold: both Holm contrasts reject, ratios 7.66 and 4.42 >= 2); upper bound 0.2596 > 0.15, so **not span-weak** -> `C = intermediate`, outcome-table row `unlisted_confirm_intermediate` (B confirm, C intermediate; `q1_decision/decision.json`). The spec's table has no wording for this cell; the nearest listed rows are R1/R2 (span-strong) and R3 (span-weak). A wording must be decided by the user and recorded before use.

P3 point checks: span >= 0.25: yes (0.2515; but the CI includes values below 0.25); span >= 2 x haar0: yes; span >= 2 x rdict: yes; amp >= all: yes (0.142 vs 0.108).

Interactions (`interactions.csv`, paired draws): full - all - error = +0.3501 [0.342, 0.359]; full - span - cospan = -0.0871 [-0.091, -0.083]; all - amp - flip = -0.0880 [-0.092, -0.084]; flip - flip_on - flip_off = -0.0135 [-0.016, -0.010]. Note amp (0.142) + flip (0.054) = 0.196 vs all 0.108: the code-level pieces are strongly sub-additive too.

Other pre-registered checks (`summary.json` descriptive, `restoration_macro.csv`):
- P-BOS: bos_only = 0.0043 [0.0023, 0.0065] (< 0.05, met); full_bos - full = +0.0034 [0.0013, 0.0054] (<= 0.05, met; full_bos 0.4170).
- P-LAYER (descriptive): full_L6 0.3443 < full_L12 0.4136 < full_L18 0.5654 (order met; whole-residual patch at deeper layers recovers more).
- P-FLOOR: ulp_jitter = 0.0002 [-0.0012, 0.0015] (|share| <= 0.01, met).

## I.4 E: language-group controls (INT4; same file set)

| config (per language on its own text, macro over 27) | share | sentence CI |
|---|---|---|
| group K64 | 0.0197 | [0.0165, 0.0228] |
| act (activity-matched, 3 draws) | 0.0108 | [0.0088, 0.0128] |
| nm64 (norm-matched, 3 draws, selected on FLORES dev) | 0.0081 | [0.0064, 0.0098] |
| rand64 (random supported non-selective, 3 draws) | 0.0023 | [0.0013, 0.0033] |

- P-E: group - nm64 <= 0.01: **not met** (0.0116, CI 0.0083 to 0.0147, `contrasts.csv`); group > rand64: met (+0.0174). [ERRATUM 5] The sentence-bootstrap CI and the Holm p-values hold the 27 languages fixed. Pipeline language-cluster CI (`q1_followup/cluster_contrasts.csv`, B = 2000, seed 1): group - nm64 = +0.0116 [0.0030, 0.0236], positive in 17 of 27 languages, leave-one-language-out range [0.0073, 0.0126]; group - rand64 +0.0174 [0.0078, 0.0304] (18/27); group - act +0.0089 [-0.0002, 0.0222] (12/27, interval includes 0). All seven H-Q1 language-cluster CIs: `cluster_contrasts.csv`; sensitivity B: `cluster_sensitivity_b.csv` (22 languages, clean draws only: +0.0063 [-0.0003, 0.0144], includes 0, 13 of 22 positive).
- Decision rule E (through nm64 as pre-decided): `language_features_carry_more` (lower CI > 0 and point >= 0.01 margin; `q1_decision/decision.json`). The margin is exceeded by 0.0016 only.
- nm64 eval-energy match (`q1_restoration/nm64_energy.csv`, `summary.json`): nm64 energy / group energy has median 0.959, range 0.621 to 1.070; the three worst matches are eng_Latn 0.62, yor_Latn 0.68, lao_Laoo 0.70 (these are exactly three of the five languages whose nm64 draws are all flagged in Part II.B; the controls there carry LESS perturbation energy than the group, which favours the group).
- Per-language group share ranges from -0.006 (kan_Knda) to 0.122 (yor_Latn); yor 0.122 and sun 0.104 dominate the macro (`restoration_by_language.csv`).

## I.5 Within-language FVU test (spec 3.5; source `q1_fvu/within_language.csv`, `within_language_collinearity.csv`, `summary.json`; sentence-id cluster bootstrap B = 2000, seed 4; units: nats per token per within-language SD of the predictor; y = [g_full - g_all - g_err]/N per sentence, language fixed effects)

| model | predictor | beta | 95 % CI | p |
|---|---|---|---|---|
| FVU alone | fvu | +0.00105 | [-0.00004, 0.00221] | 0.068 |
| with log N and mean abs x | fvu | +0.00825 | [0.00628, 0.01028] | 0.001 |
| | log N | -0.00740 | [-0.00943, -0.00534] | 0.001 |
| | mean abs x | +0.00087 | [-0.00055, 0.00242] | 0.242 |

Within-language correlations (z-scored within language): FVU with log N 0.882, FVU with |x| -0.771, log N with |x| -0.789; VIFs 4.40, 4.74, 2.48 (all < 10). The "uninformative" threshold (|corr| >= 0.9) is not reached, so the test is informative but close to it for FVU with log N. **Decision (rule, `summary.json` `decision.outcome`): `not_separated`.** The positive controlled FVU coefficient flips against an equal-and-opposite log N coefficient, so it cannot be read as an FVU effect.

---

# Part II. Exploratory results (not pre-registered as rules; spec section 9 and post-hoc looks)

## II.A Section 9.1 A: energy is not loss (source `q1_sensitivity/a_energy_vs_share_27lang.csv`, `a_energy_vs_share_controls.csv`, `a_flip_counts_flagged.csv`; code `scripts/g0/srw/q1_sensitivity.py`)

[ERRATUM 4] The column called "energy captured" below is |delta|^2/|dx|^2, the SIZE of the patch. It equals the captured energy only for orthogonal projections (span, cospan, haar, rdict, full); for the non-projection patches (all, error, flip, group, nm64, act, rand64, amp) it is not captured energy, and the captured quantity is R2 = 1 - sum |dx - delta|^2 / sum |dx|^2. Read the R2 column (and `share_per_r2` in `q1_followup/share_per_r2_macro.csv`), not the size column, for statements about how much of the damage a patch explains. Definitions: energy/size = macro over languages of sum |delta|^2 / sum |dx|^2 (INT4, devtest tokens); share = restoration share from I.3/I.4; "share per energy" = share / size.

| config | share (loss) | patch size \|delta\|^2/\|dx\|^2 [ERRATUM 4: captured energy = R2] | R2 | share per size |
|---|---|---|---|---|
| span | 0.2515 | 0.2536 | 0.2534 | 0.99 |
| cospan | 0.2493 | 0.7466 | 0.7464 | 0.33 |
| haar0 | 0.0328 | 0.0461 | 0.0459 | 0.71 |
| haar1 | 0.0346 | 0.0461 | 0.0459 | 0.75 |
| rdict | 0.0569 | 0.0558 | 0.0556 | 1.02 |
| all (dr) | 0.1076 | 0.6633 | 0.0022 | 0.16 |
| error (de) | -0.0441 | 0.9978 | 0.3367 | -0.04 |
| full (dx) | 0.4136 | 1.0000 | 1.0000 | 0.41 |
| amp | 0.1418 | 0.1237 | 0.1365 | 1.15 |
| flip | 0.0538 | 0.5031 | -0.0979 | 0.11 |
| group K64 | 0.0197 | 0.0235 | 0.0033 | 0.84 |
| nm64 | 0.0081 | 0.0206 | 0.0067 | 0.40 |
| act | 0.0108 | 0.0248 | 0.0066 | 0.44 |
| rand64 | 0.0023 | 0.0040 | 0.0012 | 0.57 |

Readings (exploratory):
- [ERRATUM 4] The error patch is as large as 99.8 % of |dx|^2 (size, not captured energy; pooled |de|^2/|dx|^2 0.993 in the geometry file) but its R2 is only 0.337 and patching it makes the loss worse (share -0.044); the code patch is 66 % of |dx|^2 in size, has R2 = 0.002 and recovers 10.8 % of the loss gap; the flip patch is 50 % in size with R2 = -0.098 (it adds error) and share +0.054. The earlier sentences 'the error term holds 99.8 % of the energy' and 'the code patch holds 66 %' mislabelled patch size as captured energy. Per unit of R2, group vs nm64 is 0.0197/0.0033 vs 0.0081/0.0067 (share/R2 5.98 vs 1.21; R2 < 0.01 for both, so the ratios are unstable; `share_per_r2_macro.csv`).
- Span versus random subspaces (orthogonal projections, so size = captured energy = R2): the span holds 25.4 % of the energy against 4.6 % (haar) and 5.6 % (rdict), and its loss share is proportional (0.99 per unit energy vs 0.71 and 1.02). The large span - haar contrast is therefore mostly an energy effect; the data do not show extra loss concentration in the span. The cospan holds 75 % of the energy but only 25 % of the loss share (0.33 per unit), so the loss is concentrated in the span relative to the cospan, yet span + cospan falls short of full by 0.087 (interaction).
- Group versus nm64: patch sizes are close (0.0235 vs 0.0206), R2 is 0.0033 vs 0.0067, shares differ by a factor 2.4 (share per size 0.84 vs 0.40; per R2 5.98 vs 1.21), consistent with the positive group - nm64 contrast; not consistent with "language features carry damage in proportion to their share of the perturbation" for the macro.

Flip counts of the flagged features (INT4, 442,613 tokens, pooled over languages; `a_flip_counts_flagged.csv`; F+ = switched OFF by quantization = geometry `cnt_off`, F- = switched ON = `cnt_on`; rank among all 16384 features by pooled count):

| feature | INT4 F+ (rate; rank) | INT4 F- (rate; rank) | INT6 F+ / F- | ISO4 F+ / F- |
|---|---|---|---|---|
| 1041 | 13301 (3.0 %; 12) | 6064 (1.4 %; 75) | 2893 / 2388 | 1918 / 2064 |
| 6810 | 6637 (1.5 %; 57) | 14648 (3.3 %; 8) | 2578 / 2686 | 1262 / 1158 |
| 4667 | 34 (0.008 %; 11898) | 3 (0.0007 %; 14545) | 12 / 12 | 15 / 29 |
| 1178 | 0 | 0 | 0 / 0 | 0 / 0 |

1041 and 6810 are among the most frequently flipped features of the SAE (top 12 and top 8 in one direction, with several times more flips under INT4 than under the matched-norm ISO4 control: 13301/6064 vs 1918/2064 and 6637/14648 vs 1262/1158), so they are not benign controls for flip-driven effects. 1178 never flips (it is active in both states or in neither at every token) and 4667 almost never; their danger as control members is through amplitude, not flips. Per language, 1041 and 6810 flip at up to 8 % of tokens (zho_Hans F+ 8.3 % for 1041; jpn/zho F- about 6.6 to 7.1 % for 6810); English 1041: F+ 6.0 %, F- 3.7 %.

## II.B Section 9.1 B: nm64 controls without flagged features (1041, 6810, 4667, 1178; source `q1_sensitivity/b_contrast.csv`, `b_draws_excluded.csv`, `b_per_language.csv`; same sentence draws as the pre-registered contrast; flagged list from `controls_q1.json` itself, matches `q2_english/q1_controls_flagged_features.csv` for the languages in that file)

| variant | languages | group share | nm64 share | group - nm64 | 95 % CI | p |
|---|---|---|---|---|---|---|
| (i) all draws (= pre-registered) | 27 | 0.0197 | 0.0081 | +0.0116 | [0.0083, 0.0147] | 0.001 |
| (ii) languages with >= 1 clean draw, all draws | 22 | 0.0158 | 0.0098 | +0.0060 | [0.0029, 0.0091] | 0.001 |
| (iii) same 22 languages, clean draws only | 22 | 0.0158 | 0.0095 | +0.0063 | [0.0032, 0.0094] | 0.001 |

Draws excluded per language (nm64, 3 draws each; flagged features in the excluded draws in brackets; `b_draws_excluded.csv`): **all 3 draws excluded (language dropped from (ii) and (iii)): eng_Latn (1178, 4667, 6810), zho_Hans (1178), jpn_Jpan (1178), yor_Latn (1178, 4667), lao_Laoo (1178).** Excluded draws per language: 3 of 3 (the five dropped languages above); 2 of 3: amh_Ethi, ibo_Latn, kan_Knda, khm_Khmr, pol_Latn, por_Latn, rus_Cyrl, sun_Latn; 1 of 3: hin_Deva, kor_Hang, vie_Latn; none: ben_Beng, deu_Latn, fra_Latn, hau_Latn, ind_Latn, spa_Latn, tam_Taml, tel_Telu, tha_Thai, tur_Latn, ukr_Cyrl. In total 34 of the 81 nm64 draws are excluded; feature 1178 is in most of them (it never flips, II.A). Group sets: only English's group contains a flagged feature (1041); rand64 draws with a flagged feature: fra (1), kan (1), por (1), yor (1), zho (1).

Reading (exploratory): [ERRATUM 1] dropping the five fully contaminated languages (eng, zho, jpn, yor, lao; the earlier claim that they contain 'the two largest positive contrasts, yor and eng' was wrong: English's group-minus-nm64 of +0.0146 ranks 9th of 27; the dropped set contains yor, rank 1 with +0.1225, and lao, rank 4 with +0.0268; the five largest overall are yor 0.1225, sun 0.0669, tur 0.0327, lao 0.0268, por 0.0197, `b_per_language.csv`) halves the contrast to +0.006 and its CI stays above 0, but the value is below the 0.01 margin of the pre-registered rule, so the E label "carry more" does not survive in this sensitivity analysis while the sign does. The dropped set is not a random subset (yor is 0.0045 of the 0.0116 on its own), so (ii) is a different estimand from (i), not a corrected (i).

Section 9.1 C (coordinate 334 covariate, GPU) was not run; the J1 files store no per-sentence coordinate-334 magnitude.

## II.C Other exploratory looks

- Cross-language FVU (exploratory, seen before; `q1_fvu/report.md`, `cross_language*.csv`, unchanged from `q1_fvu_prev/`): Spearman of FVU with the interaction I = full - all - error across 27 languages 0.93 (CI 0.81 to 0.97); FVU, tokens per sentence and rms norm are not separable across languages (VIF up to 57). The pre-registered within-language test (I.5) does not rescue an FVU mechanism.
- Matched-size comparison (spec confound 9; `q1_geometry/geometry_by_common_bins.csv`, bins = deciles of pooled INT4+INT6 |dx|/|x|, median cos(dr, de)): [ERRATUM 2] at the same perturbation size INT4 and ISO4 differ by 0.007 to 0.030 in bins 5 to 8 (bin 5: -0.516 vs -0.508; bin 6: -0.459 vs -0.466; bin 7: -0.432 vs -0.450; bin 8: -0.409 vs -0.439) but by 0.052 in bin 9 (-0.367 vs -0.419; the earlier statement 'within 0.01 to 0.03 in bin 9' was wrong), and by 0.05 to 0.21 in the sparse low bins 0 to 4 (about 8,000 tokens in total; bin 3: -0.257 vs -0.464, bin 4: -0.330 vs -0.504), where ISO4 is the MORE anti-aligned one (`geometry_by_common_bins.csv`); INT6 vs ISO6 differ by about 0.04 (bin 0: -0.781 vs -0.743; bin 4: -0.708 vs -0.670; real quantization is MORE anti-aligned than isotropic at INT6, LESS at INT4). phi_flip at matched size is lower for the real perturbation (bin 5: INT4 0.837 vs ISO4 0.919; INT6 bin 0 0.930 vs 0.968).
- One distinct token population: 8086 of the 442,613 INT4 tokens (1.83 %) have |dx|/|x| < 0.1, and 98.9 % of them (8001) are the first content token (`pos` = 1, directly after BOS); their median phi_flip is 0.333 and they dominate the lowest |dx|/|x| bins. [ERRATUM 6] These counts are not in any repo CSV; recomputed 2026-12-08 from the job file `geometry_INT4.pt` (columns `rel_dx`, `pos`, `phi_flip`; sha256 `2cbbb9badb29...`, matches `ada_sha256.txt`): 8086 tokens with `rel_dx` < 0.1, 8100 tokens at `pos` 1 in total. They are included in all pre-registered statistics (BOS excluded as specified); medians are insensitive to them.
- Per-language cos(dr, de) at INT4 ranges from -0.502 (lao_Laoo) to -0.373 (eng_Latn); at INT6 from -0.783 (lao) to -0.695 (eng) (`geometry_by_language.csv`): the sign is uniform across all 27 languages.

---

## What these CIs do not cover
One GPTQ calibration seed (artifact sha256 e595f8af... INT4, 2f6bb0b9... INT6), one SAE (Gemma Scope 16k, layer 12), one model, FLORES devtest only, 300 translations per language; the sentence-position CI conditions on the 27 languages (the language-cluster CI is wider: listed in I.3 for the shares and, for the contrasts, in `q1_followup/cluster_contrasts.csv`); BOS excluded; the span, haar and rdict patches are static per token and use the FP donor (oracle localization measures, not deployable repairs); the ISO control is isotropic in the residual space, which is only one possible random perturbation (it is not a Gaussian weight-noise state; experiment D); INT6 restoration was not run so no INT6 loss statement exists.

## Suspicious or to check before writing
1. C = "intermediate" is a real, unlisted outcome: span 0.2515 with lower CI 0.2432; do not report it as "span-strong" or "span-weak".
2. ISO similar: the headline mechanism (code/error cancellation) is not GPTQ-specific. rho_r < 1 at INT4.
3. P-E point prediction fails by 0.0016 and the rule label does not survive the flagged-draw exclusion (II.B).
4. [ERRATUM 3] Spec sha256: resolved, the job hash equals the spec truncated before section 9 (I.1).
5. FLOOR is exactly zero (not informative about numerical noise; gates G-BRIDGE bitwise confirms determinism).
6. Within-language FVU: the "not separated" outcome rests on the alone model (p = 0.068); the collinearity with log N (0.88) is near the 0.9 limit.

## Provenance
- Job: `/home/karma/Documents/ANLP/project/transfer_runs/srw-q1-full-120402` (input sha256 lists in each `provenance.json`; e.g. `restore_INT4_bounds.pt` 0b131d7e..., `controls_q1.json` 35dcce61...).
- Commands (cwd `scripts/g0`, local venv): `../../.venv/bin/python -m srw.run_q1_analysis --job-dir <job> --out out/srw/q1_{geometry,restoration,fvu,decision} --part {geometry,restoration,within,decide}`; `python -m srw.q1_sensitivity --job-dir <job> --out out/srw/q1_sensitivity`. All bootstrap B = 2000 with the frozen seeds.
- Outputs: `out/srw/q1_geometry/`, `q1_restoration/`, `q1_fvu/` (the earlier CPU-only cross-language report and CSVs were not overwritten; copy in `q1_fvu_prev/`), `q1_decision/decision.json`, `q1_sensitivity/`.
