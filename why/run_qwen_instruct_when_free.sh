#!/usr/bin/env bash
# Run the Qwen-instruct bias scoring on the first GPU with >= 30 GB free.
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
while true; do
    g=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '$2>30000{print $1; exit}')
    [[ -n $g ]] && break; sleep 120
done
echo "$(date) qwen_instruct on GPU $g"
CUDA_VISIBLE_DEVICES=$g ../cyclic_pilot/.venv/bin/python bias_scoring.py --model qwen_instruct --batch 64 > logs/qwen_instruct.log 2>&1 \
    && echo "$(date) done" || echo "$(date) FAILED"
