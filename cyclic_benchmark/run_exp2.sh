#!/usr/bin/env bash
# Step 2 of the run order: two full fine-tunes (main design), then Experiment 2 full-code infilling
# on the base (pre) and final fine-tuned (post) checkpoints. Runs after run_exp1.sh releases the GPUs.
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="$PWD/logs/.mpl"
py=../.venv/bin/python
CKPT=${CKPT:-$PWD/checkpoints}
mkdir -p logs results/infill "$CKPT"
exec 8>logs/run_exp2.lock
flock -n 8 || { echo "run_exp2 already active" >&2; exit 1; }
echo "$(date) waiting for step 1"
flock logs/run_exp1.lock true   # blocks until run_exp1.sh exits
grep -q "finished with status 0" logs/run_exp1.log || echo "$(date) WARNING: step 1 did not finish cleanly"

for model in llada dream; do
    out="$CKPT/$model-full-main"
    if [[ -f "$out/step-01049/config.json" ]]; then echo "$(date) [$model] full fine-tune exists"; continue; fi
    echo "$(date) [$model] full fine-tune"
    $py -m torch.distributed.run --nproc_per_node 2 --master_port 29521 train.py --model "$model" \
        --method full --design main --out "$out" > "logs/train_${model}_full_main.log" 2>&1 \
        || { echo "$(date) [$model] training FAILED"; exit 1; }
    echo "$(date) [$model] full fine-tune done"
done

infill() {  # model gpu label [checkpoint]
    local model=$1 gpu=$2 label=$3 ckpt=${4:-}
    local dest="results/infill/$model/$label.jsonl"
    [[ -f "$dest" ]] && return 0
    CUDA_VISIBLE_DEVICES=$gpu $py infill.py --model "$model" --label "$label" ${ckpt:+--checkpoint "$ckpt"} \
        --out "$dest" > "logs/infill_${model}_${label}.log" 2>&1 || { echo "$(date) infill $model $label FAILED"; return 1; }
    echo "$(date) infill $model $label done"
}
status=0
( infill llada 0 base && infill llada 0 full-step-01049 "$CKPT/llada-full-main/step-01049" ) & a=$!
( infill dream 1 base && infill dream 1 full-step-01049 "$CKPT/dream-full-main/step-01049" ) & b=$!
wait $a || status=1
wait $b || status=1
for model in llada dream; do
    $py analyse_infill.py --pre "results/infill/$model/base.jsonl" --post "results/infill/$model/full-step-01049.jsonl" \
        --out "results/infill/$model/summary_full" > "logs/analyse_infill_${model}_full.log" 2>&1 || status=1
done
echo "$(date) step 2 finished with status $status"
exit $status
