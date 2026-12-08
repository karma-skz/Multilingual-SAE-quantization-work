# Q1 report: can a sparse autoencoder localize GPTQ damage at layer 12? (job 120402)

Gemma-2-2B, Gemma Scope 16k SAE at layer 12, GPTQ INT4 (and INT6 for geometry), FLORES-200 devtest, 27 languages x 300 sentences, one GPTQ calibration seed. BOS is never edited or scored. Wording follows the Opus verdict `q1_opus_verdict.md` (authoritative where it conflicts with the Sonnet draft `q1_analysis_draft.md`, which now carries the errata of that verdict). Every number names its CSV (under `out/srw/`). **Pre-registered** = the rules of spec section 3.1 (rule hash `41933ca3...`, fixed before any Q1 data). **Exploratory** = spec section 9 sensitivity analyses, the CPU follow-ups in `q1_followup/` and all post-hoc looks; none of them changes a pre-registered verdict.

## 1. Verdict first

**Answer to Q1: yes for damage energy, no for a GPTQ-specific mechanism.**

- The active-feature span (about 4 % of the 2304 dimensions, mean 91.6 active features per token) holds 25.4 % of the damage energy (random-dictionary subspace 5.6 %, Haar 4.6 %) and recovers 25.1 % of the loss gap. Loss recovery is proportional to the energy captured: 0.99 per unit for the span, 1.02 for the random dictionary subspace (pre-registered tables, plus exploratory R2 reading). The data therefore do not show damage concentrated in the span beyond its energy share.
- Codes and error are anti-aligned: cos(dr, de) = -0.413 at INT4 and -0.732 at INT6, but a matched-norm isotropic perturbation gives the same anti-alignment (ISO4 -0.442, ISO6 -0.698). It is a generic property of this JumpReLU SAE under perturbations of this size, not a GPTQ effect.
- Code-level restoration works through amplitude changes (share 0.142); feature flips are 76 % of |dr|^2 at INT4 but recover only 0.054, and flips are what the error term cancels (cos(flip, error) -0.457 vs cos(amp, error) -0.031).
- Restoring the code change and the error change separately gives 0.108 and -0.044, jointly (the whole residual) 0.414: strongly non-additive, full - all - error = +0.350. The restorable damage is split between the active dictionary span (0.251) and its complement (0.249), with a further -0.087 interaction. It is not "mostly in the SAE reconstruction error".
- Language features carry little of the damage in absolute terms (group of 64 language-selective features: 2.0 % of the gap), more per unit perturbation than matched non-language features (0.8 %), but the excess is concentrated in a few languages (Yoruba, Sundanese) and is not robust to dense-feature exclusion or to resampling the languages.

**Over-reads to avoid:** "codes overreact to GPTQ"; "damage lies in the span beyond its energy"; "dark matter outside the span" (the complement holds as much as the span); "reconstruction quality (FVU) drives non-additivity"; calling the whole-residual 0.414 a ceiling or upper bound; "language features carry more damage than controls" as a robust result.

### Pre-registered outcomes (spec 3.1)

| item | verdict (pre-registered rule) | key numbers |
|---|---|---|
| B geometry | **confirm** | cos(dr,de) INT4 -0.413 [-0.431, -0.401], INT6 -0.732 [-0.743, -0.721]; rho_r INT6 1.273 (>1 as predicted); phi_flip 0.756 / 0.885 (pooled); `q1_geometry/geometry_macro.csv` |
| ISO control | **similar** (no prior direction) | INT - ISO: +0.029 [0.019, 0.033] (INT4), -0.035 [-0.044, -0.032] (INT6), inside the 0.1 band; `iso_vs_int.csv` |
| C restoration | **intermediate** (row absent from the spec outcome table): described as "between our pre-stated strong and weak thresholds" | span share 0.2515 [0.2432, 0.2596]: point value passes P3 (>= 0.25, >= 2x Haar 0.0328, >= 2x rdict 0.0569, amp 0.142 > all 0.108), but the lower bound is below 0.25 (not span-strong) and the upper bound above 0.15 (not span-weak); `q1_decision/decision.json` |
| Holm H-Q1 (7 contrasts) | all reject, p_Holm 0.0070 (smallest possible with B = 2000) | sentence bootstrap with the 27 languages held fixed; language-cluster intervals in section 2 |
| P-E | **not supported as a point prediction** | group - nm64 +0.0116 [0.0083, 0.0147], above the 0.01 margin by 0.0016; the predicted outcome was "<= 0.01 (proportional)". The rule label "carry more" is fragile (see section 2) and the spec leaves open whether "carry more" needs the point or the lower CI bound above 0.01 (lower bound 0.0083 is below it) |
| group - rand64 | supported | +0.0174 [0.0142, 0.0206] |
| BOS / FLOOR / layers | supported | bos_only 0.0043, ulp_jitter 0.0002, layer 6 / 12 / 18 whole-residual 0.344 / 0.414 / 0.565 |
| Within-language FVU | **not separated** | FVU alone +0.00105 [-0.00004, 0.00221]; with log N: FVU +0.00825 but log N -0.00740; FVU vs log N within-language correlation 0.88 |

## 2. Language-cluster intervals (exploratory follow-up 1; `q1_followup/cluster_contrasts.csv`, `cluster_sensitivity_b.csv`; resample the 27 languages, B = 2000, seed 1)

The pre-registered intervals and Holm p-values resample sentences with the languages fixed, so they do not cover language-to-language variation. Pipeline language-cluster intervals for the H-Q1 family (point = mean over languages of the per-language difference, identical to the pipeline point; checked to 1e-9):

| contrast | point | sentence CI (pre-reg.) | language-cluster CI | languages positive | leave-one-language-out range |
|---|---|---|---|---|---|
| span - all | +0.1438 | [0.137, 0.151] | [0.120, 0.170] | 27/27 | [0.136, 0.147] |
| span - haar0 | +0.2187 | [0.210, 0.226] | [0.202, 0.236] | 27/27 | [0.215, 0.222] |
| span - rdict | +0.1946 | [0.187, 0.202] | [0.179, 0.211] | 27/27 | [0.191, 0.197] |
| amp - all | +0.0341 | [0.025, 0.045] | [0.009, 0.063] | 18/27 | [0.025, 0.037] |
| group - nm64 (E) | +0.0116 | [0.0083, 0.0147] | [0.0030, 0.0236] | 17/27 | [0.0073, 0.0126] |
| group - rand64 | +0.0174 | [0.0142, 0.0206] | [0.0078, 0.0304] | 18/27 | [0.0136, 0.0184] |
| group - act | +0.0089 | [0.0054, 0.0123] | [-0.0002, 0.0222] | 12/27 | [0.0043, 0.0098] |

Sensitivity B (nm64 controls without the draws that contain a flagged dense feature 1041/6810/4667/1178; same sentence draws; exploratory, spec 9.1):

| variant | languages | group | nm64 | group - nm64 | sentence CI | language-cluster CI | positive |
|---|---|---|---|---|---|---|---|
| (i) all draws (= pre-registered) | 27 | 0.0197 | 0.0081 | +0.0116 | [0.0083, 0.0147] | [0.0030, 0.0236] | 17/27 |
| (ii) languages with a clean draw, all draws | 22 | 0.0158 | 0.0098 | +0.0060 | [0.0029, 0.0091] | [-0.0005, 0.0140] | 12/22 |
| (iii) same 22, clean draws only | 22 | 0.0158 | 0.0095 | +0.0063 | [0.0032, 0.0094] | [-0.0003, 0.0144] | 13/22 |

Reading: the span, Haar and rdict contrasts and span - all survive language resampling (all languages positive). The E contrast is positive with a language-cluster interval that excludes 0 (+0.003 to +0.024) but is wide, contains the 0.01 margin, and is positive in only 17 of 27 languages; Yoruba alone contributes 0.0045 of the 0.0116. After removing the five languages whose three nm64 draws all contain a flagged feature (eng, zho, jpn, yor, lao) the contrast is +0.006 and its language-cluster interval includes 0. The group - act contrast does not clear 0 across languages. The five largest per-language group - nm64 contrasts are yor 0.1225, sun 0.0669, tur 0.0327, lao 0.0268, por 0.0197 (English +0.0146 ranks 9th; `q1_sensitivity/b_per_language.csv`).

## 3. Energy is not loss (exploratory; `q1_sensitivity/a_energy_vs_share_*.csv`, `q1_followup/share_per_r2_macro.csv`)

Captured energy is R2 = 1 - sum|dx - delta|^2 / sum|dx|^2; for non-projection patches the quantity |delta|^2/|dx|^2 is the patch size, not captured energy (erratum 4 of the verdict). Share per R2 (R2 <= 0 gives no ratio; R2 < 0.01 means the ratio is unstable):

| config | share | patch size | R2 | share / R2 |
|---|---|---|---|---|
| span | 0.2515 | 0.2536 | 0.2534 | 0.99 |
| cospan | 0.2493 | 0.7466 | 0.7464 | 0.33 |
| haar0 | 0.0328 | 0.0461 | 0.0459 | 0.71 |
| rdict | 0.0569 | 0.0558 | 0.0556 | 1.02 |
| full (whole residual) | 0.4136 | 1.0000 | 1.0000 | 0.41 |
| amp | 0.1418 | 0.1237 | 0.1365 | 1.04 |
| error | -0.0441 | 0.9978 | 0.3367 | -0.13 |
| all (code change) | 0.1076 | 0.6633 | 0.0022 | 49.5 (R2 tiny) |
| flip | 0.0538 | 0.5031 | -0.0979 | not defined (R2 < 0) |
| group K64 | 0.0197 | 0.0235 | 0.0033 | 5.98 (R2 tiny) |
| nm64 | 0.0081 | 0.0206 | 0.0067 | 1.21 (R2 tiny) |
| act | 0.0108 | 0.0248 | 0.0066 | 1.64 (R2 tiny) |
| rand64 | 0.0023 | 0.0040 | 0.0012 | 1.87 (R2 tiny) |

- The error term is a patch as large as |dx|^2 (size 0.998), reproduces 33.7 % of the damage energy (R2), and patching it makes the loss worse. The code patch has R2 = 0.002 yet recovers 10.8 % of the loss gap. Every energy statement must carry the loss share.
- Span versus random subspaces (orthogonal projections): the span advantage is almost exactly proportional to the energy it contains. The complement holds 75 % of the energy but only 25 % of the loss share (0.33 per unit).
- Group K64 versus nm64: similar patch size, group R2 half of nm64's, and a share 2.4 times larger. Both R2 values are below 0.01, so the per-R2 ratios (5.98 vs 1.21) are descriptive only.
- Flagged dense features (`q1_sensitivity/a_flip_counts_flagged.csv`): 1041 and 6810 are among the most frequently flipped features of the SAE (top 12 and top 8 in one direction) with several times more flips under INT4 than under ISO4; 1178 never flips and sits in most excluded nm64 draws (34 of 81 draws are excluded); 4667 almost never flips. The nm64 eval-energy mismatch is exactly in the contaminated languages (nm64/group energy eng 0.62, yor 0.68, lao 0.70; median 0.959; `q1_restoration/nm64_energy.csv`), which favours the group.

## 4. Real versus isotropic perturbation (INT - ISO paired differences; exploratory: only cos(dr,de) was pre-registered, `q1_followup/iso_paired.csv`; two-stage cluster bootstrap, B = 2000, seed 2, same draws for both states)

| statistic | INT4 | ISO4 | INT4 - ISO4 [95 % CI] | INT6 | ISO6 | INT6 - ISO6 [95 % CI] |
|---|---|---|---|---|---|---|
| cos(dr, dx), macro median | 0.368 | 0.151 | +0.217 [0.211, 0.220] | 0.223 | 0.080 | +0.143 [0.139, 0.146] |
| \|dr\|^2/\|dx\|^2 (s_r, pooled) | 0.669 | 0.431 | +0.237 [0.212, 0.247] | 1.660 | 1.119 | +0.541 [0.494, 0.594] |
| phi_flip, macro median | 0.783 | 0.895 | -0.112 [-0.118, -0.107] | 0.898 | 0.957 | -0.059 [-0.060, -0.055] |
| phi_flip, pooled | 0.756 | 0.886 | -0.130 [-0.135, -0.126] | 0.885 | 0.955 | -0.070 [-0.072, -0.068] |

The real quantization perturbation is more visible to the dictionary than an isotropic perturbation of the same norm: the code change tracks the residual change more closely (cos(dr, dx) +0.22 at INT4 and +0.14 at INT6, as predicted, about +0.2 at INT4) and has a smaller flip share. The code/error anti-alignment is nevertheless equal within 0.04 (generic). Matched-size comparison (`geometry_by_common_bins.csv`, deciles of pooled INT4+INT6 |dx|/|x|): INT4 and ISO4 differ by 0.007 to 0.030 in bins 5 to 8 and by 0.052 in bin 9 (-0.367 vs -0.419); in the sparse low bins 0 to 4 (about 8,000 tokens) ISO4 is more anti-aligned by 0.05 to 0.21. At INT6 the real perturbation is more anti-aligned than ISO6 by about 0.04. FLOOR is exactly 0 (bitwise determinism), so it carries no information; ISO, size-matched bins and ulp_jitter cover the numerical-noise question. One token population stands apart: 8086 of 442,613 INT4 tokens (1.83 %) have |dx|/|x| < 0.1, 98.9 % of them the first content token (position 1), median phi_flip 0.333 (computed from `geometry_INT4.pt`).

## 5. Language heterogeneity (exploratory; `q1_followup/spearman_exploratory.csv`, `per_language_inputs.csv`)

- Group share per language ranges from -0.006 (kan) to 0.122 (yor; 0.122 [0.093, 0.152], 37 % of Yoruba's whole-residual share 0.326). High: yor 0.122, sun 0.104, tur 0.047, hau 0.038. About zero or negative: deu, spa, fra, ind, kan (`q1_restoration/restoration_by_language.csv`).
- Group share per unit of group patch size is highest for sun 2.65 and por 1.98 (the two Q3 harm-drop languages with the largest values; ad hoc, `group_share_per_energy`), then tur 1.78, tha 1.60, yor 1.42.
- Spearman (27 languages, language-bootstrap CI, seed 5; exploratory): group share vs group patch size rho 0.69 [0.43, 0.84]; group share vs quantization gap rho 0.14 [-0.31, 0.56]; group share vs the Q2 whole-residual share (`q2_lowrank/restoration_by_language.csv`, config rescue_full) rho 0.06 [-0.39, 0.48]; group - nm64 vs gap rho 0.03 and vs Q2 whole-residual share rho -0.14 (both intervals include 0); group share per R2 (21 languages with R2 > 0) vs gap rho 0.03, vs Q2 whole-residual share rho 0.29 [-0.20, 0.73]. So group share tracks how large the group patch is, and not the language's gap or how restorable it is by the whole residual. The Q3 comparison (E1 dE) is not run here.
- Hypothesis (not tested): in lower-resource or less English-like languages the language-selective features are loss-relevant carriers of damage; Yoruba and Sundanese lead, Turkish and Hausa follow; the large European languages show nothing. Not established, because 17 of 27 languages are positive and the effect rests on a few.

## 6. Paper consequences (verdict section "Paper changes")

1. Replace "most restorable damage lies in the SAE reconstruction error" (NAACL): the error patch is -4.4 %, span 25.1 %, cospan 24.9 %, interaction +35.0 points. New statement: restorable damage is split between the active dictionary span and its complement and is strongly non-additive across code and error.
2. Keep 2.0 / 10.8 / -4.4 / 41.4 % (reproduced). Fill nm64 0.81 %, rand64 0.23 %, act 1.08 %, layer 6 34.4 %, layer 18 56.5 %.
3. Title claim: defensible in absolute terms (2.0 % of the gap); soften the comparative to "more per unit perturbation than matched non-language features (0.8 %), but the excess is concentrated in a few languages and not robust to dense-feature exclusion". The Q2 energy-normalised K64 note gets Q1 support.
4. Code/error cancellation is a generic SAE property (ISO control), not a GPTQ effect.
5. C is described as "between our pre-stated strong and weak thresholds".

## What these results do not cover

One GPTQ calibration seed (INT4 artifact sha256 e595f8af..., INT6 2f6bb0b9...), one SAE (Gemma Scope 16k, layer 12), one model, FLORES devtest only, 300 translations per language; sentence-position intervals condition on the 27 languages (section 2 adds the cluster intervals); BOS excluded; the span, Haar and rdict patches are static per token and use the full-precision donor (oracle localization measures, not deployable repairs); the isotropic control is one random perturbation (not a Gaussian weight-noise state); INT6 restoration was not run (no INT6 loss statement); the J1 files store no per-sentence coordinate-334 magnitude, so spec 9.1 C was not run; the Q3 comparison of section 5 and the proposed GPU follow-ups (loss under ISO perturbation, nm64 redrawn without dense features, second GPTQ seed) are not done.

## Provenance

- Job: SLURM 120402 (`srw-q1-full`), host gnode046, 35,055 s, peak GPU 9.87 GB, `meta_q1.json` complete, all gates ok (27, abort gates included); snapshot `repo_srw_20261208e` (commit field `dc090fe45fe457eb24e8af881cd10144e0008cdf+plain-copy-uncommitted-srw-20261208e`; that hash no longer resolves after the history rewrite).
- wandb run id: `5ef25f45` (content of `wandb_run_id.txt`, sha256 `9b89b814...`).
- Spec hash: the job recorded `a78b6f0def023968eb4c0fea624dba02355f8dfd4ed890ae4ee338ab6b1d8cae`. Verified 2026-12-08: sha256 of the first 71,691 bytes of the current `docs/superpowers/plans/2026-12-08-q1-q2-q3-experiment-specs.md` (everything before the blank line preceding heading "## 9. Pre-declared sensitivity analyses added after Q2") equals that hash; the whole file now hashes to `2126436ac549bfd436f7cfd38f29642b627997db112b96550266901ff9f4d0a0`. Section 9 was added after submission; the job ran on the spec as it stood minus section 9. Frozen rule hash (`q1_analysis.RULES`): `41933ca36006bc93ebf772b9e933c8565048f24dad34f0895123754f98aabb67`.
- Local job copy: `/home/karma/Documents/ANLP/project/transfer_runs/srw-q1-full-120402` (all 28 files listed in `ada_sha256.txt` verified: OK; ada_sha256.txt itself and gpu_mem.log are not in the list). Input sha256 (full list in each `provenance.json`): `restore_INT4_bounds.pt` 0b131d7e6be7ea23..., `restore_INT4_span.pt` f30832f15bc3832b..., `restore_INT4_controls.pt` e1ea68c4f86590e9..., `geometry_INT4.pt` 2cbbb9badb29c3159..., `geometry_ISO4.pt` c67c63e11c1b54e1..., `controls_q1.json` 35dcce6110d36d60..., `span_rank_INT4.pt` 4a8b75a77e703ca4....
- Commands (cwd `scripts/g0`, local venv; bootstrap B = 2000, frozen seeds): `../../.venv/bin/python -m srw.run_q1_analysis --job-dir <job> --out ../../out/srw/q1_{geometry,restoration,fvu,decision} --part {geometry,restoration,within,decide}`; `python -m srw.q1_sensitivity --job-dir <job> --out ../../out/srw/q1_sensitivity`; `python -m srw.q1_followup --job-dir <job> --out ../../out/srw/q1_followup --q1-restoration ../../out/srw/q1_restoration --q2 ../../out/srw/q2_lowrank` (cluster seed 1, geometry seed 2, Spearman seed 5, sentence draws seed 0; cross-checks against the pipeline CSVs to 1e-9 are gates of the script).
- Output files (sha256 prefixes of headline files): `q1_restoration/restoration_macro.csv` d9532170..., `contrasts.csv` 4052bedaf..., `restoration_by_language.csv` 699e01df...; `q1_geometry/geometry_macro.csv` c3277c16..., `iso_vs_int.csv` 025bdcfe..., `geometry_by_common_bins.csv` 8b877577...; `q1_decision/decision.json` be8a1a30...; `q1_sensitivity/b_contrast.csv` da947398..., `b_per_language.csv` 3b7fec4f..., `a_energy_vs_share_27lang.csv` 5e2621cd..., `a_energy_vs_share_controls.csv` 9dce8c14...; `q1_followup/cluster_contrasts.csv` 9fc198e0..., `cluster_sensitivity_b.csv` 0b9543dc..., `iso_paired.csv` bca1a304..., `spearman_exploratory.csv` 71d36824..., `share_per_r2_macro.csv` 185b92d3..., `share_per_r2_by_language.csv` 59cf2c5b..., `per_language_inputs.csv` 5022a2f0...; `q1_fvu/within_language.csv` 4b69e7f6....
- Tests: `scripts/g0/tests/test_srw_q1_sensitivity.py`, `test_srw_q1_followup.py`.
- HF archive (uploaded 2026-12-08 from the Ada login node with `scripts/g0/hf_artifacts.py upload`, spec `reports/g0/hf_spec_srw_q1_full.json`): dataset repo `karma-skz/always-late-artifacts`, prefix `srw/q1_full_120402/`, HF commit `c1d7a3de577edecedd579682f95c348d2090ef5a`, 28 files 318.5 MB (all job files incl. the five 62 MB `geometry_*.pt`; `wandb/` not uploaded), `verify` ok (no missing, no size mismatch), per-upload manifest `srw/q1_full_120402/MANIFEST.sha256` sha256 `eabcb8ad31b6c2c5876d620fe3ba143135e5db561978504a14ed454712c7a478`; the per-file sha256 list is that manifest (local copy `out/srw/job_meta/srw-q1-full-120402/HF_MANIFEST.sha256`; examples: `gates.json` 83061ec4..., `meta_q1.json` 2850a29d..., `provenance.json` 9f362c8a..., `geometry_INT4.pt` 2cbbb9ba..., `restore_INT4_span.pt` f30832f1...). The local analysis outputs under `out/srw/q1_*` were not uploaded (small, tracked in git). wandb: run `5ef25f45` (project `anlp-project`) synced from the Ada login node 2026-12-08 (offline run `offline-run-20261208_074635-5ef25f45` finished syncing). Small job metadata mirrored in `out/srw/job_meta/srw-q1-full-120402/`.
