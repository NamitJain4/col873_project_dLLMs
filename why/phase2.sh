#!/usr/bin/env bash
# Starts when the three Dream ablation fine-tunes finish (GPUs 0-2).
set -uo pipefail
cd "$(dirname "$0")"
B=cyclic_pilot/benchmark
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
while pgrep -f "run_ablations.sh" > /dev/null; do sleep 120; done
echo "$(date) ablations finished"
C=checkpoints
basin() {  # gpu label ckpt|base
    local arg=(); [[ $3 != base ]] && arg=(--checkpoint "$3")
    [[ -f $B/results/basin/$2.meta.json ]] && return
    echo "$(date) basin $2"
    (cd $B && CUDA_VISIBLE_DEVICES=$1 ../.venv/bin/python basin.py --label "$2" "${arg[@]}" > logs/basin_$2.log 2>&1) \
        || echo "$(date) basin $2 FAILED"
}
gpu0() {
    basin 0 dream-base base
    for s in 00105 00262 00524 01049; do basin 0 dream-full1p-$s $C/dream-full-main/step-$s; done
    basin 0 dream-lora4ep-04196 $C/dream-lora-main-4ep/step-04196
    basin 0 dream-full4ep-02098 $C/dream-full-main-4ep/step-02098
    basin 0 dream-full4ep-04196 $C/dream-full-main-4ep/step-04196
    for s in low high suffix; do basin 0 dream-lora4ep-$s-04196 $C/dream-lora-main-4ep-$s/step-04196; done
}
gpu1() {
    local jobs=()
    for s in low high suffix; do jobs+=(dream:lora4ep-$s-04196:$C/dream-lora-main-4ep-$s/step-04196); done
    (cd $B && ./run_why.sh 1 "${jobs[@]}")
    jobs=()
    for e in 01049 02098 03147; do
        jobs+=(qwen25:lora4ep-$e:$C/qwen25-lora-main-4ep/step-$e)
        for s in "" -low -high -suffix; do jobs+=(dream:e32-lora4ep$s-$e:$C/dream-lora-main-4ep$s/step-$e); done
    done
    # elbo-only, 32 masks, for the matched-fit curves
    for j in "${jobs[@]}"; do
        IFS=: read -r m l ck <<< "$j"
        [[ -f $B/results/why_mia/$m/$l.meta.json || -f $B/logs/why_${m}_$l.log ]] && continue
        echo "$(date) why $m $l"
        (cd $B && CUDA_VISIBLE_DEVICES=1 ../.venv/bin/python why_mia.py --model $m --label $l --checkpoint $ck \
            --masks 32 --parts elbo,code > logs/why_${m}_$l.log 2>&1) || echo "$(date) why $l FAILED"
    done
}
gpu2() {  # matched fit: does Dream reach Qwen's memorisation if trained 3x longer?
    local out=$PWD/$B/$C/dream-lora-main-12ep
    [[ -f $out/step-12588/adapter_config.json ]] && return
    echo "$(date) dream lora 12ep"
    (cd $B && CUDA_VISIBLE_DEVICES=2 ../.venv/bin/python train.py --model dream --method lora --design main --epochs 12 \
        --save-steps 6294,9441,12588 --out "$out" > logs/train_dream_lora_main_12ep.log 2>&1) || echo "$(date) 12ep FAILED"
}
gpu0 > phase2_gpu0.log 2>&1 &
gpu1 > phase2_gpu1.log 2>&1 &
gpu2 > phase2_gpu2.log 2>&1 &
wait
echo "$(date) phase2 done"
