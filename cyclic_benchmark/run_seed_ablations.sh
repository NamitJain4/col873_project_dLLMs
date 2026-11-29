#!/usr/bin/env bash
# Replication: second seed for the key Dream ablation (uniform vs suffix), plus the suffix ablation on LLaDA.
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
py=../.venv/bin/python; C=$PWD/checkpoints
run() {  # gpu model schedule seed
    local out="$C/$2-lora-main-4ep-$3-s$4"
    [[ -f $out/step-04196/adapter_config.json ]] || CUDA_VISIBLE_DEVICES=$1 $py train.py --model $2 --method lora --design main \
        --epochs 4 --mask-schedule $3 --seed $4 --out "$out" > "logs/train_$2_lora_main_4ep_$3_s$4.log" 2>&1 \
        || { echo "$(date) train $2 $3 s$4 FAILED"; return; }
    echo "$(date) trained $2 $3 s$4"
    CUDA_VISIBLE_DEVICES=$1 $py why_mia.py --model $2 --label lora4ep-$3-s$4-04196 --checkpoint "$out/step-04196" \
        > "logs/why_$2_lora4ep-$3-s$4.log" 2>&1 || echo "$(date) why $2 $3 s$4 FAILED"
}
run 0 dream uniform 1 & run 1 dream suffix 1 & run 3 llada suffix 0 &
wait; echo "$(date) seed ablations done"
