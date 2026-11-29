#!/usr/bin/env bash
# Basin/soft-noise worker: claims checkpoints via mkdir locks so several GPUs share one list. Usage: basin_pool.sh GPU
cd "$(dirname "$0")/cyclic_pilot/benchmark"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
gpu=$1; C=checkpoints; mkdir -p results/basin/locks
list=(dream-full1p-00105:$C/dream-full-main/step-00105 dream-full1p-00262:$C/dream-full-main/step-00262
      dream-lora4ep-04196:$C/dream-lora-main-4ep/step-04196 dream-lora4ep-suffix-04196:$C/dream-lora-main-4ep-suffix/step-04196
      dream-full1p-00524:$C/dream-full-main/step-00524 dream-full1p-01049:$C/dream-full-main/step-01049
      dream-full4ep-04196:$C/dream-full-main-4ep/step-04196 dream-lora4ep-01049:$C/dream-lora-main-4ep/step-01049
      dream-lora4ep-low-04196:$C/dream-lora-main-4ep-low/step-04196 dream-lora4ep-high-04196:$C/dream-lora-main-4ep-high/step-04196
      dream-full4ep-02098:$C/dream-full-main-4ep/step-02098)
for j in "${list[@]}"; do
    l=${j%%:*}; ck=${j#*:}
    mkdir results/basin/locks/$l 2>/dev/null || continue
    echo "$(date) gpu$gpu basin $l"
    CUDA_VISIBLE_DEVICES=$gpu ../.venv/bin/python basin.py --label $l --checkpoint $ck --masks 2 > logs/basin_$l.log 2>&1 \
        || echo "$(date) FAILED $l"
done
echo "$(date) gpu$gpu pool done"
