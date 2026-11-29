#!/usr/bin/env bash
# Runs after the GPU-3 estimator queue. Usage: run_bias.sh GPU
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
gpu=$1
while pgrep -f "run_why.sh $gpu" > /dev/null; do sleep 60; done
for m in dream_base qwen_base llada_base dream_instruct llada_instruct qwen_instruct; do
    [[ -f results/$m.meta.json ]] && continue
    if [[ $m == qwen_instruct ]]; then until grep -q '^DONE' logs/download_qwen_instruct.log; do sleep 120; done; fi
    echo "$(date) $m"
    CUDA_VISIBLE_DEVICES=$gpu ../cyclic_pilot/.venv/bin/python bias_scoring.py --model $m --batch 64 > logs/$m.log 2>&1 || echo "$(date) FAILED $m"
done
echo "$(date) bias done"
