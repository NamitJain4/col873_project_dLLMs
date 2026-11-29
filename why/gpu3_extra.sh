#!/usr/bin/env bash
# GPU 3: per-epoch ELBO (32 masks) for matched-fit curves, reverse order of phase2 gpu1 so they meet in the middle.
set -uo pipefail
cd "$(dirname "$0")/cyclic_pilot/benchmark"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
C=checkpoints; jobs=()
for e in 03147 02098 01049; do
    for s in -suffix -high -low ""; do jobs+=(dream:e32-lora4ep$s-$e:$C/dream-lora-main-4ep$s/step-$e); done
    jobs+=(qwen25:lora4ep-$e:$C/qwen25-lora-main-4ep/step-$e)
done
for j in "${jobs[@]}"; do
    IFS=: read -r m l ck <<< "$j"
    [[ -f results/why_mia/$m/$l.meta.json || -f logs/why_${m}_$l.log ]] && continue
    echo "$(date) why $m $l"
    extra=(--masks 32 --parts elbo,code); [[ $m == qwen25 ]] && extra=()
    CUDA_VISIBLE_DEVICES=3 ../.venv/bin/python why_mia.py --model $m --label $l --checkpoint $ck "${extra[@]}" \
        > logs/why_${m}_$l.log 2>&1 || echo "$(date) FAILED $l"
done
echo "$(date) gpu3 extra done"
