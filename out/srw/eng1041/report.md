# J5: Does English's 4-bit harm drop come from feature 1041? (spec section 9.3, pre-registered)

Date 2026-12-09. Ada job 121427 (`srw-eng1041-full-20261208`), GPTQ INT4 vs full precision, Gemma-2-2B, layer 12, English FLORES devtest eval split (300 sentences, 8,117 tokens). Analysis by Opus (Claude Opus 5.5).

## Verdict

**Not carried by 1041** (the pre-registered primary rule: K64 without 1041, clean controls). English's 4-bit harm drop belongs to the other 63 features of its group, not to the dense feature 1041:

1. Without 1041 the drop stays: dE = -0.0151 nats/token [-0.0233, -0.0075] (63 features, clean controls), against -0.0157 [-0.0240, -0.0078] with all 64.
2. 1041's own part of the drop is indistinguishable from zero: Delta_1041 = dE_K64 - dE_without = -0.0005 [-0.0021, +0.0010] (control-free).
3. Feature 1041 alone barely matters for English loss: ablating it costs 0.0016 nats/token at FP (0.0019 at INT4), about 1% of the group's excess harm (0.168).
4. The same verdict holds for the size-matched variant (1041 replaced by rank-65 feature 6490: dE -0.0154 [-0.0236, -0.0076], Delta -0.0003 [-0.0019, +0.0014]) and with the E1 control draws and with all 5 draws (6 of 6 secondary verdicts "not carried by 1041").

Together with 9.2 (the drop survives clean control draws), this means the English drop is neither a control artifact nor a dense-feature artifact. The caveat in `headline_findings.md` 2.6 ("its K64 group itself contains 1041, so the drop may come from ablating a dense non-language feature (untested)") is resolved. The caveat in the NAACL "Density screens" paragraph ("we did not test whether removing feature 1041 changes any English ablation result") is now tested. Removing it changes nothing material. The density lesson still stands for controls and geometry (6810 in control draws; overlap with coordinate 334), but feature 1041 itself has almost no causal weight on English text prediction.

Prior (recorded before the job): carried 0.45, shared 0.25, not carried 0.20, inconclusive 0.10. That prior was wrong: the outcome I rated 0.20 happened. The reasoning that "the top-ranked, densest member carries a large share" failed because 1041 has almost no effect on loss on its own.

**Gate G-REPRO passed exactly.** With the E1 control draws (0-2) the run reproduces English E1 to the last digit: E_FP 0.17281323378506522, E_INT4 0.15413276227773698, dE -0.01868047150732824, L_FP 3.45072418551863, L_INT4 3.516747579226225 (all differences 0.0). The job's `phase1_func_run` gates (split equals full, scale-one identity, donor self-identity, sham identity) are all true, and the INT4 artifact sha256 equals the frozen value (`e595f8af...`).

## Table 1: English excess harm (nats/token, paired sentence bootstrap, B = 10,000, 95% percentile CIs)

| controls | variant | E_FP | E_INT4 | dE | Delta (= dE_K64 - dE_variant) | verdict |
|---|---|---|---|---|---|---|
| clean {0,3} (primary) | K64 (64) | 0.1678 [0.1461, 0.1900] | 0.1521 [0.1309, 0.1740] | -0.0157 [-0.0240, -0.0078] | | |
| clean {0,3} | **K64 minus 1041 (63)** | 0.1662 [0.1447, 0.1884] | 0.1511 [0.1298, 0.1730] | **-0.0151 [-0.0233, -0.0075]** | **-0.0005 [-0.0021, +0.0010]** | **not carried by 1041** |
| clean {0,3} | K64, 1041 -> 6490 (64) | 0.1661 [0.1445, 0.1882] | 0.1507 [0.1294, 0.1726] | -0.0154 [-0.0236, -0.0076] | -0.0003 [-0.0019, +0.0014] | not carried by 1041 |
| E1 {0,1,2} | K64 | 0.1728 [0.1509, 0.1955] | 0.1541 [0.1325, 0.1764] | -0.0187 [-0.0269, -0.0109] | | |
| E1 {0,1,2} | K64 minus 1041 | 0.1712 [0.1492, 0.1938] | 0.1531 [0.1315, 0.1752] | -0.0181 [-0.0263, -0.0105] | -0.0005 [-0.0021, +0.0010] | not carried by 1041 |
| E1 {0,1,2} | K64, 1041 -> 6490 | 0.1711 [0.1491, 0.1937] | 0.1527 [0.1311, 0.1747] | -0.0184 [-0.0266, -0.0108] | -0.0003 [-0.0019, +0.0014] | not carried by 1041 |
| all {0..4} | K64 | 0.1720 [0.1501, 0.1946] | 0.1546 [0.1331, 0.1767] | -0.0174 [-0.0256, -0.0098] | | |
| all {0..4} | K64 minus 1041 | 0.1704 [0.1485, 0.1930] | 0.1536 [0.1321, 0.1756] | -0.0169 [-0.0250, -0.0093] | -0.0005 [-0.0021, +0.0010] | not carried by 1041 |
| all {0..4} | K64, 1041 -> 6490 | 0.1703 [0.1483, 0.1928] | 0.1532 [0.1317, 0.1751] | -0.0171 [-0.0252, -0.0095] | -0.0003 [-0.0019, +0.0014] | not carried by 1041 |

Baseline loss: L_FP 3.4507, L_INT4 3.5167. Delta does not depend on the control set (controls cancel). Full table: `variants.csv`; rule output: `decision.json`.

## Table 2: Feature 1041 alone, all 27 languages (descriptive; S = loss rise from ablating 1041, nats/token)

English ranks first (S_FP 0.0016, S_INT4 0.0019); German 0.0010 and Russian 0.0013 follow; median over the 27 languages 0.00023 (FP) and 0.00026 (INT4); range -0.0009 to 0.0016. Four other languages reach at least half of English's S_FP (rus, deu, ind, ukr). Per language: `single_feature.csv`. All values are at most 1% of a typical K64 group effect, so 1041's density (it fires on 45% of English tokens and up to 34% in another language) does not translate into a loss effect anywhere. No CIs. Read this as "1041 is causally weak", not as evidence for or against its selectivity.

## What these CIs do not cover

The sentence bootstrap is over the 300 English sentences of one GPTQ artifact (one calibration draw), at layer 12, for one SAE. Control-draw choice is covered only through the three control sets shown. The Q3 generation check (output language and repetition) was not rerun for K64 without 1041. "Not carried" is a statement about the loss-based excess harm only. The result says nothing about WHY English's harm falls at 4 bits (the drop's mechanism stays open, as for Portuguese and Sundanese).

## Provenance

- Code: `scripts/g0/srw/eng1041_run.py` (sha256 4c92bd957552af91941050b540617457a6d315c5073f7a2860a737ee54d7e3b1), `scripts/g0/srw/eng1041_analysis.py` (30877d40c37b8d97..., LF), tests `scripts/g0/tests/test_srw_eng1041.py` (13 pass locally and on Ada). Ada snapshot `/home2/karma/duan-verify/phase1/repo_srw_20261208h` (COMMIT `cf0d1b2+plain-copy-uncommitted-srw-20261208h`).
- Job: 121427, gnode065, COMPLETED 0:0, 45:36 (GPTQ build 1,210 s, FP 717 s, INT4 717 s); smoke 121385 (8 sentences, COMPLETED 0:0; differs from E1 only on two short sentences, because of batch shape).
- Item files (sha256): `func_lm_eval_FP.pt` bc617bb9bff484c33bab10a841ca330305d37b359f91ef1d6bc79f6d856e3628, `func_lm_eval_INT4.pt` 54ca9406593e8c41c7e651ae70176b75d616d89c599e2fd29f1c33210d048a6f, `meta_eng1041.json` 1f8929f81f5187e4f4e740b0766a406a0fcee6bb9f17763f35cb26e670d092c9. The local recomputation of the analysis equals the job's own `meta_eng1041.json` analysis exactly.
- HF dataset repo, prefix `srw/eng1041_full_121427/`, commit f8401a69c57635017b98368e0acc937f75f4914d, 9 files, `verify` ok, manifest sha256 f0a2f8c9ceb0ee7d232dbdb449942fb987978e7cdd2a52555fedf99d960b79bf (per-file list: `out/srw/job_meta/srw-eng1041-full-121427/HF_MANIFEST.sha256`; spec `reports/g0/hf_spec_srw_eng1041_full.json`).
- wandb (project anlp-project): full run `9570dd8e`, smoke `c0337086`, both synced from the Ada login node.
- Local fetch: `C:/Users/shard/transfer_runs/srw-eng1041-full-121427` (Shardul's PC; all files sha256-checked against Ada).
- Reproduce the tables (about 10 s CPU) from `scripts/g0`: `python -c "import torch; from srw import eng1041_analysis as an; a=torch.load('<dir>/func_lm_eval_FP.pt',weights_only=False); b=torch.load('<dir>/func_lm_eval_INT4.pt',weights_only=False); an.write_tables(an.analyse(a['items'],b['items'],list(a['languages'])),'../../out/srw/eng1041')"`.
