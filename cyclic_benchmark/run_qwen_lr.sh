#!/usr/bin/env bash
# Fit-matched autoregressive control. At the diffusion fine-tunes' learning rate (2e-5) Qwen2.5-7B overfits
# the whole training set within 4 epochs (member natural loss 0.15 vs held-out 3.7), so every MIA attack is at
# ceiling. Same data, schedule and 4 epochs at lower learning rates, to find a setting whose degree of fit
# (member vs held-out natural loss, code CE) is closer to the diffusion models', then the MIA suite at every
# epoch. Starts after run_mia_epochs.sh (needs both GPUs for FSDP).
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py=../.venv/bin/python
CKPT=$PWD/checkpoints
exec 9>logs/run_qwen_lr.lock
flock -n 9 || { echo "already active" >&2; exit 1; }
flock logs/run_mia_epochs.lock true
for lr in 2e-6 5e-6; do
    out=$CKPT/qwen25-full-main-4ep-lr$lr
    [[ -f $out/step-04196/config.json ]] && continue
    echo "$(date) qwen25 full lr $lr"
    $py -m torch.distributed.run --nproc_per_node 2 --master_port 29545 train.py --model qwen25 --method full \
        --design main --epochs 4 --lr $lr --out "$out" > logs/train_qwen25_full_main_4ep_lr$lr.log 2>&1 \
        || echo "$(date) qwen25 lr $lr FAILED"
done
lane() {  # gpu lr
    export CUDA_VISIBLE_DEVICES=$1
    local lr=$2 s label
    for s in 01049 02098 03147 04196; do
        label=full4ep-lr$lr-step-$s
        [[ -f results/mia/qwen25/$label.meta.json ]] && continue
        echo "$(date) mia qwen25 $label"
        $py mia.py --model qwen25 --checkpoint $CKPT/qwen25-full-main-4ep-lr$lr/step-$s --label $label \
            > logs/mia_qwen25_$label.log 2>&1 || echo "$(date) mia qwen25 $label FAILED"
    done
}
lane 0 2e-6 & a=$!
lane 1 5e-6 & b=$!
wait $a; wait $b
echo "$(date) run_qwen_lr finished"
