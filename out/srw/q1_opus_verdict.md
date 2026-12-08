# Q1 verification and verdict (Opus, 2026-12-08), job 120402

Authoritative for wording; supersedes the draft `q1_analysis_draft.md` where they conflict. Numbers verified against raw files in `out/srw/q1_*`.

## Corrections to the Sonnet draft
1. II.B: "dropped languages include the two largest positive contrasts, yor and eng" is wrong. English's group-minus-nm64 (0.0146) ranks 9th; dropped set contains yor (1st, 0.1225) and lao (4th, 0.0268). Largest: yor 0.1225, sun 0.0669, tur 0.0327, lao 0.0268, por 0.0197 (`q1_sensitivity/b_per_language.csv`).
2. II.C: "INT4 and ISO4 within 0.01-0.03" fails in bin 9 (-0.367 vs -0.419, diff 0.052; `geometry_by_common_bins.csv`).
3. Spec hash VERIFIED: the job's spec sha256 (a78b6f0d...) equals the current spec truncated before section 9. The job ran on the spec exactly as it stood minus section 9 (added after submission).
4. "Error term holds 99.8% of energy" / "code patch 66%" is |delta|^2/|dx|^2, the patch SIZE, not captured energy, for non-projection deltas (all, error, flip, group, nm64). Captured quantity is R2 (`q1_sensitivity/a_energy_vs_share_27lang.csv`): error R2 0.337 share -0.044; all R2 0.002 share 0.108; flip R2 -0.098 share 0.054. Use R2 per-unit tables (group vs nm64: 0.0197/0.0033 vs 0.0081/0.0067, `a_energy_vs_share_controls.csv`).
5. Missing language-cluster CI for the E contrast (Holm p-values hold the 27 languages fixed). Ad hoc (not a pipeline file, do not cite as-is): group-nm64 27 languages ~[0.003, 0.023]; 22 clean languages ~[-0.0003, 0.0145] (includes 0); 17/27 languages positive. Pipeline cluster CIs needed.
6. "8086 tokens at position 1" and "k_t mean 91.6, range 6-251" are not in any repo CSV: source from job .pt or drop.

## Verdicts
| item | verdict |
|---|---|
| P1 cos(dr,de) INT4 -0.4135 [-0.4309,-0.4012], INT6 -0.7322; rho_r INT6 1.27 | supported |
| P2 flips (phi 0.756/0.885; cos_flip_e -0.457 vs cos_amp_e -0.031) | supported |
| B rule | confirm |
| ISO | similar: anti-alignment is generic to the JumpReLU SAE (ISO4 -0.4425, ISO6 -0.6977); INT-ISO +0.029 / -0.035 |
| P3 span 0.2515 [0.2432,0.2596] >=0.25 point, >=2x haar0 (0.0328) and rdict (0.0569); amp 0.1418 > all 0.1076 | met as point predictions |
| C rule | INCONCLUSIVE: "intermediate" (lower bound 0.2432 < 0.25, upper 0.2596 > 0.15); row absent from spec outcome table; wording must be set |
| Holm H-Q1 (7 contrasts, p_Holm 0.0070) | all reject |
| P-E group - nm64 = +0.0116 [0.0083,0.0147] vs margin 0.01 | NOT supported: rule label "carry more" is fragile (below margin after flagged-draw exclusion, +0.0060/+0.0063 on 22 languages; cluster CI over 22 includes 0). Ambiguity: if spec means lower CI bound >= 0.01, outcome unlisted |
| P-E group > rand64 (+0.0174) | supported |
| BOS 0.0043, ulp_jitter 0.0002, layers L6 0.344 < L12 0.414 < L18 0.565 | supported |
| Within-language FVU | not separated (FVU alone CI includes 0; FVU vs log N corr 0.88) |

## Answer to Q1
Yes for damage energy, no for a GPTQ-specific mechanism. Safe: the active-feature span (~4% of dimensions) takes 25.4% of damage energy (rdict 5.6%, Haar 4.6%) and recovers 25.1% of the gap, loss recovery proportional to energy (0.99 per unit; rdict 1.02). Codes and error are anti-aligned generically (ISO). Code-level restoration works via amplitude changes; flips are 76% of |dr|^2 but recover 0.054 and are what the error term cancels. Non-additivity full-all-error = +0.350.
Over-reads to avoid: "codes overreact to GPTQ"; "damage lies in the span beyond its energy"; "dark matter outside the span" (C not span-weak); "FVU drives non-additivity"; calling 0.414 a ceiling.
Post hoc: the real perturbation is more visible to the dictionary than isotropic noise: cos(dr,dx) INT4 0.368 vs ISO4 0.151; INT6 0.223 vs ISO6 0.080; s_r 0.669 vs 0.431 (`geometry_macro.csv`). Paired CI still needed.

## Confounds
Dense features 1041/6810/4667/1178: 1178 never flips but sits in most excluded nm64 draws; nm64 eval-energy mismatch is exactly the contaminated languages (eng 0.62, yor 0.68, lao 0.70; `nm64_energy.csv`). FLOOR is exactly 0 (bitwise determinism), no information; ISO/size-matched bins/ulp_jitter cover it.

## Paper changes
- NAACL main.tex ~l.83 "The jump from 10.8% to 41.4% means most restorable layer-12 damage lies in the SAE reconstruction error" is CONTRADICTED (error patch -4.4%, span 25.1%, cospan 24.9%, interaction +35.0 pts). Replace with: restorable damage is split between the active dictionary span and its complement and is strongly non-additive across code and error.
- Keep 2.0/10.8/-4.4/41.4 (reproduced exactly). Fill todos: nm64 0.81%, rand64 0.23%, act 1.08%, layer 6 34.4%, layer 18 56.5%.
- Title claim defensible in absolute terms (2.0% of gap); soften comparative: "carry little of the damage (2.0%), more per unit perturbation than matched non-language features (0.8%), but the excess is concentrated in a few languages and not robust to dense-feature exclusion". Q2's energy-normalised K64 note gets Q1 support.
- Describe code/error cancellation as a generic SAE property citing ISO.

## Linguistically interesting (exploratory)
Group share is heterogeneous: high yor 0.122 [0.093,0.152] (37% of Yoruba's full-patch 0.326), sun 0.104; ~0 or negative deu, spa, fra, ind, kan. Ad hoc: group share per unit group energy highest sun 2.65, por 1.98 (the two Q3 harm-drop languages); Spearman of group share vs group energy 0.70. Hypothesis: in lower-resource / less English-like languages language features are loss-relevant carriers of damage.

## Follow-ups
CPU: (1) pipeline language-cluster CIs for all H-Q1 contrasts; (2) paired INT-ISO bootstrap for cos(dr,dx), s_r, phi_flip from geometry_*.pt (predict INT > ISO in cos(dr,dx) by ~0.2); (3) exploratory Spearman of per-language group share (and per R2) vs gap, Q2 whole-residual share, Q3 E1 dE (predict por/sun outliers); (4) report R2-based share-per-unit tables.
GPU small: (1) section 9.1 C coordinate 334 projected out + FVU covariate; (2) nm64 redrawn without the four dense features, E stage only (~45 min; predict ~0.006 < margin); (3) loss under ISO perturbation (is loss GPTQ-specific); (4) second GPTQ seed, geometry only (~2 min/state; predict within +-0.02); (5) optional INT6 restoration (descriptive).
