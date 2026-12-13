# Association-retention study (D-035): index

**Reporting update, 30 October 2026:** The follow-ups selected in Q16 have been completed. Association retention measures language-label stability; later interventions show that label stability and effect preservation are different quantities. The old options and plans below retain their historical status. Current synthesis, research paper, current status.

Question: do the SAE features selected as language-selective before quantization keep their language association across all 27 languages after RTN weight quantization? Exploratory, mask regime, Gemma-2-2B, layer-12 Gemma Scope 16k SAE, FLORES-200.

| file | what it is |
|---|---|
| [`interpretation.md`](interpretation.md) | the reading of the results, with limits (start here) |
| `results/eq/association_retention.md` | generated report, equal-budget stream, 1,000 paired bootstrap draws (also `analysis.json`, `language_summary.csv`) |
| `results/all/association_retention.md` | generated report, all-token stream, aggregate profile (no intervals) |
| [`results/crosscheck-eq/crosscheck.md`](results/crosscheck-eq/crosscheck.md) | firing-rate view against activation-mean view; status against the historical correlation |
| `results/robustness-eq/robustness.md` | support-rule sensitivity; loss against baseline covariates |
| [`results/within-language/report.md`](results/within-language/report.md) | **A2, D-066:** is the loss of association predicted by the full-precision margin, within language? lost fraction by margin quintile, within-language AUROC, fixed-effects logistic regression, floor comparison, cohort without English (also `analysis.json`, `loss_by_margin_quintile.csv`; figure [`fig_loss_by_margin_light.png`](results/within-language/fig_loss_by_margin_light.png), dark and SVG next to it) |
| [`results/margin-function/report.md`](results/margin-function/report.md) | **A3, D-067:** does the function of a feature (F5 write-side similarity W1) depend on the margin that predicts the association loss? within-language Spearman, AUROCs for the association loss and for the function event on the same features, fixed-effects regression, cohort without English (also `analysis.json`, `margin_vs_function.csv`; figure [`fig_margin_auroc_light.png`](results/margin-function/fig_margin_auroc_light.png), dark and SVG next to it) |
| `artifact_inventory.md`, `frozen_cohort_manifest.json` | what the old saved files could support; frozen cohort and provenance |

Plan and design: `docs/superpowers/plans/2026-10-21-language-association-retention.md`.

Code (`scripts/g0/`, each with tests in `scripts/g0/tests/` or `tests_torch/`): `phase1_association_inventory.py`, `phase1_association_metrics.py`, `phase1_association_collect.py` (the sink behind `--association-profiles` of `phase1_run.py`), `phase1_association_analysis.py`, `phase1_association_crosscheck.py`, `phase1_association_robustness.py`; plain checks `check_association_headline_independent.py` and `check_association_retained_share.py`; launchers `run_phase1.sbatch` and `run_association_analysis.sbatch`.

Large artifacts (not in git): the 2.76 GB sidecar and the full per-feature tables are on Ada under `/home2/karma/duan-verify/out/phase1/association-full`. In the private Hugging Face dataset (`runs/phase1/association-full`, verified 2026-10-21): the aggregate profiles, the manifest and the generated analysis directories; the 243 per-sentence shards (about 2 GB) are on Ada only because the cluster's uplink is too slow.
