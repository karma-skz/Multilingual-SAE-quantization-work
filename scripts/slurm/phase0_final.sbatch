#!/bin/bash
# Final-submission Phase-0 runs on the Ada cluster (gnode004, partition u22).
#   sbatch scripts/slurm/phase0_final.sbatch
# Edit the account / env lines for your allocation. Rough cost on one A40:
# ~1-2 GPU-hours in total; every run is independent and resumable by tag.
#SBATCH --job-name=alwayslate-phase0
#SBATCH --partition=u22
# #SBATCH --nodelist=gnode004
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=reports/slurm-%x-%j.log
##SBATCH --account=<your-account>

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
# source activate <env>   # needs transformers>=4.50 (requirements.txt pins 5.17.0)
export HF_HOME="$PWD/data/hf_cache"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
mkdir -p data/hf_cache reports paper/tables
python -m pytest tests/ -q          # CPU unit + smoke tests first; abort on failure

R=scripts/run_phase0_formal_replication.py

# 1. Main Gemma run: replication + metrics + depth + gate ablation + granularity + pruning.
#    Magnitude 0.1625 is Duan's INT6-matched sparsity; Wanda 0.4/0.5 per the plan.
python $R --model gemma-2-2b --tag gemma-2-2b --target_tokens 50000 \
    --context_modes chunked,sliding --layers 3,12,20 --topk_gate_k 82 \
    --granularities per_output_channel,per_input_channel,per_tensor \
    --wanda 0.4,0.5 --magnitude 0.1625 --budget_checkpoints 2048,10000,25000

# 2. Duan's exact budget (500k tokens needs test+train; chunked only, RTN only).
python $R --model gemma-2-2b --tag gemma-2-2b_500k --target_tokens 500000 --corpus_split test+train \
    --context_modes chunked --wanda "" --skip_ppl --budget_checkpoints 50000,200000

# 3. BOS ablation: raw stream slices with no BOS (suspected Duan-pipeline difference;
#    their chunked FP PPL of 458 is far above a healthy Gemma-2-2B baseline).
python $R --model gemma-2-2b --tag gemma-2-2b_nobos --target_tokens 50000 --bos none \
    --context_modes chunked --wanda "" --budget_checkpoints ""

# 4. Cross-model: Llama-3.2-1B + FaithfulSAE TopK (k=48), blocks.12.hook_resid_pre.
python $R --model llama-3.2-1b --tag llama-3.2-1b --target_tokens 50000 \
    --context_modes chunked,sliding --wanda 0.4,0.5 --chunk_len 512

# 5. Causal restoration patching (idea 4): splice FP values of the INT6 non-survived
#    L12 features back into the INT6 model; fraction of the CE gap recovered vs
#    rate/peak-matched random sets, per FLORES language + WikiText-2. Reads the
#    c_j written by step 1 (reports/per_feature/phase0_gemma-2-2b_chunked_L12_jumprelu.npz).
#    The upto12 run quantizes blocks 0..12 only, so its full_resid ceiling must be ~100%.
P=scripts/run_feature_restoration_patching.py
python $P --tag gemma-2-2b_int6
python $P --tag gemma-2-2b_int6_upto12 --quant_scope upto_layer

# 6. Phase-1 RQ1/RQ2 matched survival (final-audit Sec. 1 fixes). Re-run selectivity with the
#    mid-submission settings so the report lists ALL selective feature ids (+ a per-feature npz),
#    then score every selective feature on its peak language's devtest tokens against a universal
#    partner matched on log rate + log peak and scored on the same tokens. INT7/INT6 are the
#    confirmatory bitwidths; 8/5/4 are exploratory (below the INT7 ceiling). ~10-20 min on an A40.
python scripts/run_phase1_selectivity_pipeline.py --tokens 1500 \
    --output reports/selectivity_results_27lang_v2.json
python scripts/run_phase1_survival_quintile_matching.py \
    --report reports/selectivity_results_27lang_v2.json --bitwidths 8,7,6,5,4 --tokens 10000 \
    --matching nn --match_on rate,peak --confirmatory_bitwidths 7,6 --h3_bitwidth 6 \
    --output reports/phase1_survival_results_27lang_matched.json
python scripts/statistical_analysis.py --report reports/phase1_survival_results_27lang_matched.json

python scripts/generate_master_results.py
