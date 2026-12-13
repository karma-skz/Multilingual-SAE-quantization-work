# Murder on the Residual Express

Code, results and paper sources for **"Murder on the Residual Express: Language Features Are
Causal, Not Culpable, for Quantization Damage"**.

It holds the code that produced the results, the frozen rules and checksums the runs were checked
against, and the result files.

## What this project is about

Quantizing a multilingual language model to 4 bits hurts some languages more than others.
We ask whether interpretability can show *where* that damage sits.

The model is Gemma-2-2B. A sparse autoencoder (SAE, Gemma Scope) splits one layer of the model
(layer 12) into many features, and some of those features fire mostly for one language. The
tempting story is that quantization hurts a language because it disturbs that language's
features. We test this on 27 languages from FLORES-200, with GPTQ as the 4-bit quantizer.

What we find:

* **The language features stay causal.** Switching a language's features off raises the model's
  loss on that language, at full precision and after quantization, in every language and under
  three GPTQ calibration draws.
* **They hold little of the damage.** Putting a language's 64 most active features back to their
  full-precision values recovers only a small part of the 4-bit loss. The damage is spread over
  many directions of the residual stream and arises mostly after layer 12.
* **Two controls changed our conclusions.** A weight-noise control of equal size shows that the
  small 4-bit rise in the features' effect is not specific to GPTQ, and dense features that fire
  on almost every token must be screened out before a feature is called language-specific.
* **A correction to earlier work.** Feature-survival measurements on Gemma that leave out the
  beginning-of-sequence token are distorted.

## Where to start

| you want to | go to |
|---|---|
| read the paper | `paper/srw/eacl-long/final_paper.pdf` |
| rebuild the paper | `bash paper/srw/build.sh` (needs a LaTeX installation; writes the PDF next to the source) |
| check that every cited commit exists | `python3 reproducibility/verify.py`, then read [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) |
| find where a number in the paper comes from | `paper/srw/shared/numbers.tex`: each number is a macro with a comment naming its source file |

## What is in each folder

**The paper**

| path | contents |
|---|---|
| `paper/srw/eacl-long/` | `final_paper.tex` and the built `final_paper.pdf` |
| `paper/srw/shared/` | style files, bibliography, figures, and `numbers.tex` (every number in the text) |
| `paper/plotting/` | the plotting helper used by the figure scripts |
| `docs/superpowers/` | the specifications and plans written before the experiments, with their predictions and decision rules, at the paths the code reads them from; `plans/as-run/` holds the exact copies the jobs hashed |

**The paper's experiments** (code in `scripts/g0/srw/`, results in `out/srw/`)

| what it does | results folder |
|---|---|
| restores features, or a larger subspace of the residual, to full precision and measures how much of the 4-bit loss comes back; also measures how the damage is spread across directions | `q1_restoration`, `q1_geometry`, `q1_sensitivity`, `q1_followup`, `q1_fvu`, `q1_decision` |
| tests whether a small low-rank correction fitted per language can repair the 4-bit residual | `q2_lowrank`, `q2_english` |
| checks whether the quantized model still answers in the prompted language | `q3_analysis` |
| measures how the effect of removing a language's features changes under GPTQ at 4 and 6 bits | `e1_amplification` |
| repeats the GPTQ calibration with new random samples and compares against weight noise of equal norm | `d_seeds_noise` |
| English only: removes the dense feature 1041 from the English group and re-measures | `eng1041` |
| per-job run records: wandb run id, Hugging Face upload, checksums; `archive_index.csv` summarises them | `job_meta` |

**The earlier study the experiments build on** (`reports/`, code in `scripts/g0/`)

`reports/` holds only machine-readable material: frozen analysis rules (`*freeze*.json`,
`amendment_*.json`), checksum manifests, run outputs and result tables (CSV, JSON, generated
`.md` tables). Its sub-folders:

| folder | what it covers |
|---|---|
| `reports/phase1`, `reports/survival_measurement`, `reports/survival_effect_rescue` | how well feature activations survive quantization, and whether that predicts that an intervention keeps its effect |
| `reports/association_retention` | whether features chosen as language-selective keep their language association after quantization |
| `reports/functional_validation` | whether removing a language's features hurts that language more than removing matched controls, at each precision; includes Llama-3.2-1B and Gemma-2-9B checks |
| `reports/gptq_extension` | the same questions under GPTQ, with calibration pools and a matched round-to-nearest comparison |
| `reports/intervention_transfer` | whether an edit fixed at full precision harms the quantized model as much as an edit computed inside it |
| `reports/g0` | reproduction of the prior work's baseline, and the wandb manifest |
| `out/analysis` | comparison tables across quantizers |

**Other**

| path | contents |
|---|---|
| `scripts/g0/tests/`, `tests_torch/` | unit tests (standard library only, and with the ML environment) |
| `scripts/g0/srw_ada/`, `scripts/g0/*.sbatch` | job scripts for a SLURM GPU cluster |
| `third_party/duan2026/` | vendored code of the prior work we extend, with patches and checksums |
| `reproducibility/` | `cited_commits.csv` (every cited commit, with its tree hash and where it is cited) and `verify.py` |
| `data/` | empty; datasets and model weights are fetched by `scripts/g0/fetch_*.sh` |

## Reproducing results

Models and the SAE come from Hugging Face (`google/gemma-2-2b`, `google/gemma-scope-2b-pt-res`);
text is FLORES-200. Each experiment's results folder holds the tables the paper cites, and each
run's record names the git commit that produced it. Large run artifacts are in the Hugging Face
dataset `karma-skz/always-late-artifacts`, and every run was logged to the wandb project
`karma-skz-/anlp-project`.

Many records refer to commits by hash; those commits are in this repository under `history/*`
tags. See
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).
