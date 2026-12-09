#!/bin/bash
# Experiment D (spec 9.4; plan docs/superpowers/plans/2026-12-09-experiment-d-seeds-and-noise.md, Task 2): the wrap mode of scripts/g0/run_gptq.sbatch (frozen, unchanged) with the calibration pool, the
# artifact freeze and the entry wrapper taken from the environment, so that a GPTQ artifact can be built from another calibration draw (GPTQ-s2, GPTQ-s3) or replaced by the NOISE4 state.
#   sbatch -A nlp --exclude=gnode066,gnode068,gnode069,gnode076 --export=ALL,REPO=<snapshot>[,CAL_FREEZE=..][,CAL_TEXT=..][,GPTQ_FREEZE=..][,RECORD=1][,WRAPPER=".."] scripts/g0/srw_ada/run_gptq_alt.sbatch <name> -- <entry arguments>
# Defaults are the frozen v1 pool, its freeze and gptq_ext/run_with_weights.py --entry phase1_func_run:main --weights gptq. NOISE4: WRAPPER="srw/d_run.py --entry phase1_func_run:main --weights gptq --noise-seed <k>".
# DRYRUN=1 prints the final python command (after placeholder substitution) and exits without touching the GPU. Tokens {OUT} {COMMIT} {REPO} {BASE} are replaced as in run_gptq.sbatch.
#SBATCH -p u22
#SBATCH --constraint=2080ti
#SBATCH --gres=gpu:1
#SBATCH -c 6
#SBATCH --mem=40G
#SBATCH -t 04:00:00
#SBATCH -J gptq
#SBATCH -o /home2/karma/duan-verify/logs/%x-%j.out
set -euo pipefail
NAME=${1:?name}; shift
[ "${1:-}" = "--" ] || { echo "usage: run_gptq_alt.sbatch <name> -- <entry arguments>"; exit 5; }
shift
BASE=/home2/karma/duan-verify
REPO=${REPO:-$BASE/phase1/repo}; COMMIT=$(cat $REPO/COMMIT)
OUT=$BASE/out/phase1/$NAME
CAL_FREEZE=${CAL_FREEZE:-$REPO/reports/gptq_extension/calibration_freeze.json}
CAL_TEXT=${CAL_TEXT:-$BASE/gptq/calibration}
GPTQ_FREEZE=${GPTQ_FREEZE:-$REPO/reports/gptq_extension/artifact_hashes.json}
WRAPPER=${WRAPPER:-gptq_ext/run_with_weights.py --entry phase1_func_run:main --weights gptq}
CAL="--calibration-freeze $CAL_FREEZE --calibration-text $CAL_TEXT --gptq-freeze $GPTQ_FREEZE"
[ "${RECORD:-0}" = 1 ] && CAL="$CAL --record-weights-hashes"
ARGS=(); for a in "$@"; do a=${a//\{OUT\}/$OUT}; a=${a//\{COMMIT\}/$COMMIT}; a=${a//\{REPO\}/$REPO}; a=${a//\{BASE\}/$BASE}; ARGS+=("$a"); done
read -r -a WRAP <<< "$WRAPPER"
if [ "${DRYRUN:-0}" = 1 ]; then
    echo "cd $REPO/scripts/g0 && $BASE/env/bin/python ${WRAP[*]} $CAL -- ${ARGS[*]}"; exit 0
fi
export HF_TOKEN_PATH=$BASE/hf/token
export HF_HOME=$BASE/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
mkdir -p "$BASE/logs" "$OUT"
ls $HF_HOME/hub/models--google--gemma-2-2b/snapshots/*/model-00003-of-00003.safetensors > /dev/null || { echo "model cache missing: run fetch_model.sh on the login node"; exit 3; }
for f in $CAL_FREEZE $GPTQ_FREEZE; do test -f $f || { echo "missing $f"; exit 3; }; done
test -d $CAL_TEXT || { echo "missing $CAL_TEXT"; exit 3; }
trap 'kill ${MONPID:-0} 2>/dev/null || true' EXIT
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi -L; date; hostname
nvidia-smi -L | grep -q 'GPU 0' || { echo 'no GPU visible on this node: refusing to run on the CPU'; exit 4; }
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu --format=csv,noheader -l 10 > "$OUT/gpu_mem.log" &
MONPID=$!
echo "pool: $CAL_FREEZE $CAL_TEXT freeze: $GPTQ_FREEZE wrapper: $WRAPPER"
cd $REPO/scripts/g0
$BASE/env/bin/python "${WRAP[@]}" $CAL -- "${ARGS[@]}"
date
