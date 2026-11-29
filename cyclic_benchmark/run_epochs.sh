#!/usr/bin/env bash
# Development round 2: 4-epoch fine-tunes (full lr 2e-5, LoRA r1024/a2048 lr 1e-4).
#  1. full fine-tunes, LLaDA then Dream (FSDP2 over both GPUs), checkpoint + eval at every epoch end
#  2. quick checks on every full checkpoint: swap control (association vs string familiarity)
#     and Exp-2 infilling at intact context (exact recovery), one model per GPU
#  3. LoRA fine-tunes, one model per GPU in parallel, checkpoint + eval at every epoch end
#  4. the same quick checks on every LoRA checkpoint
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="$PWD/logs/.mpl"
py=../.venv/bin/python
CKPT=$PWD/checkpoints
EPOCHS=4
mkdir -p logs results/infill
exec 7>logs/run_epochs.lock
flock -n 7 || { echo "run_epochs already active" >&2; exit 1; }
SPE=1049
STEPS=$(seq -f "%05g" $SPE $SPE $((SPE * EPOCHS)))

for model in llada dream; do
    out="$CKPT/$model-full-main-${EPOCHS}ep"
    if [[ -f "$out/step-$(printf %05d $((SPE * EPOCHS)))/config.json" ]]; then echo "$(date) [$model] full exists"; continue; fi
    echo "$(date) [$model] full fine-tune, $EPOCHS epochs"
    $py -m torch.distributed.run --nproc_per_node 2 --master_port 29541 train.py --model "$model" --method full \
        --design main --epochs $EPOCHS --out "$out" > "logs/train_${model}_full_main_${EPOCHS}ep.log" 2>&1 \
        || { echo "$(date) [$model] full training FAILED"; exit 1; }
    echo "$(date) [$model] full fine-tune done"
done

quick() {  # model gpu method
    local model=$1 gpu=$2 method=$3 s label ck
    for s in $STEPS; do
        label="$method${EPOCHS}ep-step-$s"
        ck="$CKPT/$model-$method-main-${EPOCHS}ep/step-$s"
        [[ -f results/infill/$model/swap_$label.jsonl ]] || CUDA_VISIBLE_DEVICES=$gpu $py swap_control.py --model "$model" \
            --checkpoint "$ck" --label "$label" --out "results/infill/$model/swap_$label.jsonl" \
            > "logs/swap_${model}_$label.log" 2>&1 || echo "$(date) swap $model $label FAILED"
    done
    # exact recovery at intact context for the final checkpoint (and epoch 1 for the growth curve)
    for s in $(echo "$STEPS" | sed -n '1p;$p'); do
        label="$method${EPOCHS}ep-step-$s"
        ck="$CKPT/$model-$method-main-${EPOCHS}ep/step-$s"
        [[ -f results/infill/$model/r0_$label.jsonl ]] || CUDA_VISIBLE_DEVICES=$gpu $py infill.py --model "$model" \
            --checkpoint "$ck" --label "$label" --rates 0 --n-stochastic 8 \
            --out "results/infill/$model/r0_$label.jsonl" > "logs/infill_r0_${model}_$label.log" 2>&1 \
            || echo "$(date) infill r0 $model $label FAILED"
    done
    echo "$(date) quick checks $model $method done"
}
quick llada 0 full & a=$!
quick dream 1 full & b=$!
wait $a; wait $b

lora() {  # model gpu
    local model=$1 gpu=$2 out="$CKPT/$1-lora-main-${EPOCHS}ep"
    if [[ ! -f "$out/step-$(printf %05d $((SPE * EPOCHS)))/adapter_config.json" ]]; then
        echo "$(date) [$model] LoRA fine-tune, $EPOCHS epochs"
        CUDA_VISIBLE_DEVICES=$gpu $py train.py --model "$model" --method lora --design main --epochs $EPOCHS \
            --out "$out" > "logs/train_${model}_lora_main_${EPOCHS}ep.log" 2>&1 \
            || { echo "$(date) [$model] LoRA training FAILED"; return 1; }
        echo "$(date) [$model] LoRA fine-tune done"
    fi
    quick "$model" "$gpu" lora
}
lora llada 0 & a=$!
lora dream 1 & b=$!
wait $a; wait $b
echo "$(date) run_epochs finished"
