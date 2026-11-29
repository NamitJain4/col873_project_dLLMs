#!/usr/bin/env bash
# MIA suite at every epoch checkpoint (epochs 1-3; epoch 4 already done) for the diffusion models and the
# autoregressive control: how membership signal builds up with exposure, family by family.
# GPU 0: LLaDA full+LoRA, then Qwen full; GPU 1: DREAM full+LoRA, then Qwen LoRA. Skips finished outputs.
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py=../.venv/bin/python
exec 9>logs/run_mia_epochs.lock
flock -n 9 || { echo "already active" >&2; exit 1; }
lane() {  # gpu model:method ...
    export CUDA_VISIBLE_DEVICES=$1; shift
    local spec model method s label
    for spec in "$@"; do
        IFS=: read -r model method <<< "$spec"
        for s in 01049 02098 03147; do
            label=${method}4ep-step-$s
            [[ -f results/mia/$model/$label.meta.json ]] && continue
            echo "$(date) mia $model $label"
            $py mia.py --model $model --checkpoint checkpoints/$model-$method-main-4ep/step-$s --label $label \
                > logs/mia_${model}_$label.log 2>&1 || echo "$(date) mia $model $label FAILED"
        done
    done
}
lane 0 llada:full llada:lora qwen25:full & a=$!
lane 1 dream:full dream:lora qwen25:lora & b=$!
wait $a; wait $b
echo "$(date) run_mia_epochs finished"
