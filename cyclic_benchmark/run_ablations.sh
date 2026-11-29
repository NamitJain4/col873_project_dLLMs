#!/usr/bin/env bash
# "Why" ablations: Dream LoRA (r1024, lr 1e-4, 4 epochs, same data/schedule as dream-lora-main-4ep),
# changing only the training-mask schedule. One run per GPU.
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py=../.venv/bin/python
CKPT=$PWD/checkpoints
run() {  # schedule gpu
    local s=$1 g=$2 out="$CKPT/dream-lora-main-4ep-$1"
    [[ -f $out/step-04196/adapter_config.json ]] && { echo "$s exists"; return; }
    CUDA_VISIBLE_DEVICES=$g $py train.py --model dream --method lora --design main --epochs 4 \
        --mask-schedule "$s" --out "$out" > "logs/train_dream_lora_main_4ep_$s.log" 2>&1
    echo "$(date) $s exit $?"
}
run low 0 & run high 1 & run suffix 2 &
wait
