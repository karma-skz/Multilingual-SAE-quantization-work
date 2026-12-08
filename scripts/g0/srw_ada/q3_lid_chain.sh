#!/bin/bash
# Detached chain for the remaining Q3 CPU stages on Ada. Waits for the GlotLID .done marker and lidenv, then: label check -> decode check -> lid stage -> analysis stage -> wandb offline log (+ sync attempt).
# Stops (exit 1, log says where) on the first failing step. Deletes nothing. Run: cd /home2/karma/duan-verify && setsid nohup bash phase1/repo_srw_20261208f/scripts/g0/srw_ada/q3_lid_chain.sh > /dev/null 2>&1 < /dev/null &
B=/home2/karma/duan-verify
SNAP=$B/phase1/repo_srw_20261208f
JOB=$B/out/phase1/srw-q3-full-20261208
GL=$B/hf_cache/glotlid
TOK=$B/hf_cache/hub/models--google--gemma-2-2b/snapshots/c5ebcd40d208330abc697524c919956e692655cf
PY=$B/lidenv/bin/python
LOG=$B/logs/q3_lid_chain.log
STEP=$SNAP/scripts/g0/srw_ada
AN=$JOB/analysis
exec >> $LOG 2>&1
echo "=== chain start $(date -u +%FT%TZ)"
for i in $(seq 1 720); do [ -f $GL/.done ] && grep -q LIDENV_DONE $B/logs/make_lidenv.log 2>/dev/null && break; sleep 30; done
[ -f $GL/.done ] || { echo "FAIL: glotlid .done missing"; exit 1; }
MODEL=$(cat $GL/model_path.txt)
sha256sum -c $GL/model.bin.sha256 || { echo "FAIL: model sha"; exit 1; }
cd $SNAP/scripts/g0 || exit 1
echo "--- labels $(date -u +%T)"
$PY -I $STEP/q3_check_labels.py --model "$MODEL" --prereg $SNAP/scripts/g0/srw/prereg --out $JOB/label_overrides.json --report $JOB/label_check.json || { echo "FAIL labels (see $JOB/label_check.json)"; exit 1; }
echo "--- decode $(date -u +%T)"
$PY -I $STEP/q3_check_decode.py --tokenizer $TOK --job $JOB --report $JOB/decode_check.json || { echo "FAIL decode (see $JOB/decode_check.json)"; exit 1; }
echo "--- lid stage $(date -u +%T)"
export WANDB_MODE=offline
$PY -I $SNAP/scripts/g0/srw/q3_run.py --out $JOB --prompts $JOB/prompts_q3.json --stages lid --glotlid-model "$MODEL" --tokenizer $TOK --label-overrides $JOB/label_overrides.json --no-wandb || { echo "FAIL lid stage"; exit 1; }
echo "--- analysis stage $(date -u +%T)"
$PY -I $SNAP/scripts/g0/srw/q3_run.py --out $JOB --prompts $JOB/prompts_q3.json --stages analysis --analysis-out $AN --e1-table $SNAP/out/srw/e1_amplification/gptq_int4/language_level.csv --no-wandb || { echo "FAIL analysis stage"; exit 1; }
echo "--- wandb $(date -u +%T)"
$PY -I $STEP/q3_wandb_log.py --job $JOB --analysis $AN --snapshot repo_srw_20261208f || echo "WARN wandb log failed"
echo "=== chain done $(date -u +%FT%TZ)"
touch $JOB/.lid_analysis_done
