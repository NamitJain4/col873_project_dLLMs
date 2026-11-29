#!/usr/bin/env bash
# Estimator check queue: why_mia.py over base, 4-epoch and per-epoch checkpoints. Usage: run_why.sh GPU [jobs...]
# job = model:label:checkpoint-or-"base"
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
gpu=$1; shift
for job in "$@"; do
    IFS=: read -r model label ck <<< "$job"
    [[ -f results/why_mia/$model/$label.meta.json ]] && continue
    arg=(); [[ $ck != base ]] && arg=(--checkpoint "$ck")
    echo "$(date) $model $label"
    CUDA_VISIBLE_DEVICES=$gpu ../.venv/bin/python why_mia.py --model "$model" --label "$label" "${arg[@]}" \
        > "logs/why_${model}_$label.log" 2>&1 || echo "$(date) FAILED $model $label"
done
echo "$(date) queue done"
