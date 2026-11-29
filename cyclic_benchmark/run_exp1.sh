#!/usr/bin/env bash
# Step 1 of the run order: verify both adapters, then the base-model stability pilot.
# One model per GPU. Waits for the base checkpoints to finish downloading.
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="$PWD/logs/.mpl"
py=../.venv/bin/python
mkdir -p logs results/stability
exec 9>logs/run_exp1.lock
flock -n 9 || { echo "run_exp1 already active" >&2; exit 1; }


run_model() {
    local model=$1 gpu=$2
    export CUDA_VISIBLE_DEVICES=$gpu
    until grep -q '^done' "logs/dl_${model}.log"; do sleep 30; done
    echo "$(date) [$model] download complete"
    echo "$(date) [$model] verify"
    if ! $py verify.py --model "$model" --out "results/verify_${model}.json" > "logs/verify_${model}.log" 2>&1; then
        echo "$(date) [$model] VERIFICATION FAILED — not benchmarking"; return 1
    fi
    echo "$(date) [$model] stability"
    $py stability.py --model "$model" --out "results/stability/$model" > "logs/stability_${model}.log" 2>&1 \
        || { echo "$(date) [$model] stability failed"; return 1; }
    echo "$(date) [$model] done"
}
run_model llada 0 & a=$!
run_model dream 1 & b=$!
status=0
wait $a || status=1
wait $b || status=1
$py analyse_stability.py --runs results/stability --out results/stability/summary > logs/analyse_stability.log 2>&1 || status=1
echo "$(date) finished with status $status"
exit $status
