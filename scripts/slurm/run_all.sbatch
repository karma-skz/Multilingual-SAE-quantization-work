#!/bin/bash
#SBATCH --job-name=alwayslate-final
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=reports/slurm-%x-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"

export HF_HOME="$PWD/data/hf_cache"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
mkdir -p data/hf_cache reports paper/tables

echo "=========================================================="
echo "Starting AlwaysLate Final GPU Pipeline: $(date)"
echo "Node: $(hostname) | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'Unknown')"
echo "=========================================================="

# 0. Fast CPU smoke test verification
echo -e "\n[0/5] Running test suite on CPU..."
CUDA_VISIBLE_DEVICES="" python -m pytest tests/ -q

# 1. Main Gemma replication + layout ablation + Wanda pruning + Layers
echo -e "\n[1/5] Step 1: Gemma-2-2B Replication & Ablations..."
python scripts/run_phase0_formal_replication.py \
    --model gemma-2-2b \
    --tag gemma-2-2b \
    --target_tokens 50000 \
    --context_modes chunked,sliding \
    --layers 3,12,20 \
    --topk_gate_k 82 \
    --granularities per_output_channel,per_input_channel,per_tensor \
    --wanda 0.4,0.5 \
    --magnitude 0.1625 \
    --budget_checkpoints 2048,10000,25000

# 2. Causal Restoration Patching
echo -e "\n[2/5] Step 2: Causal Restoration Patching (Layer 12)..."
python scripts/run_feature_restoration_patching.py --tag gemma-2-2b_int6
python scripts/run_feature_restoration_patching.py --tag gemma-2-2b_int6_upto12 --quant_scope upto_layer

# 3. 27-Language Selectivity + 10k-Token Matched Survival
echo -e "\n[3/5] Step 3: 27-Language Matched Survival Pipeline..."
python scripts/run_phase1_selectivity_pipeline.py --tokens 1500 \
    --output reports/selectivity_results_27lang_v2.json
python scripts/run_phase1_survival_quintile_matching.py \
    --report reports/selectivity_results_27lang_v2.json \
    --bitwidths 8,7,6,5,4 \
    --tokens 10000 \
    --matching nn \
    --match_on rate,peak \
    --confirmatory_bitwidths 7,6 \
    --h3_bitwidth 6 \
    --output reports/phase1_survival_results_27lang_matched.json
python scripts/statistical_analysis.py \
    --report reports/phase1_survival_results_27lang_matched.json

# 4. Cross-Model: Llama-3.2-1B TopK
echo -e "\n[4/5] Step 4: Llama-3.2-1B Cross-Model TopK SAE..."
python scripts/run_phase0_formal_replication.py \
    --model llama-3.2-1b \
    --tag llama-3.2-1b \
    --target_tokens 50000 \
    --context_modes chunked,sliding \
    --wanda 0.4,0.5 \
    --chunk_len 512

# 5. Master Aggregator -> LaTeX Tables
echo -e "\n[5/5] Step 5: Generating Final LaTeX Tables..."
python scripts/generate_master_results.py

echo -e "\n=========================================================="
echo "PIPELINE COMPLETED SUCCESSFULLY: $(date)"
echo "Tables generated in paper/tables/"
echo "=========================================================="
