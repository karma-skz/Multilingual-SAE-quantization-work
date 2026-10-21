#!/bin/bash
#SBATCH --job-name=alwayslate-phase1
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=reports/slurm-%x-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"

export HF_HOME="$PWD/data/hf_cache"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

echo "=========================================================="
echo "Starting Phase-1 Canonical 27-Language Rerun: $(date)"
echo "Node: $(hostname) | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'Unknown')"
echo "=========================================================="

# 1. 27-Language Selectivity Tagging (canonical 27 panel, 1500 tokens/lang)
echo -e "\n[1/3] Running 27-language selectivity pipeline..."
python scripts/run_phase1_selectivity_pipeline.py --tokens 1500 \
    --output reports/selectivity_results_27lang_v2.json

# 2. 10k-Token Matched Survival (NN on log rate & peak, exact McNemar tests)
echo -e "\n[2/3] Running 10k-token quintile-matched survival..."
python scripts/run_phase1_survival_quintile_matching.py \
    --report reports/selectivity_results_27lang_v2.json \
    --bitwidths 8,7,6,5,4 \
    --tokens 10000 \
    --matching nn \
    --match_on rate,peak \
    --confirmatory_bitwidths 7,6 \
    --h3_bitwidth 6 \
    --output reports/phase1_survival_results_27lang_matched.json

# 3. Master Aggregator -> Updates tab_matched_survival.tex automatically
echo -e "\n[3/3] Regenerating master reports and LaTeX tables..."
python scripts/generate_master_results.py

echo -e "\n=========================================================="
echo "PHASE-1 RERUN COMPLETED SUCCESSFULLY: $(date)"
echo "=========================================================="
