#!/usr/bin/env bash
# Experiments 2 (all context rates), 3-4 (wrong twin, cycling vs reset) and 5 (blinded audit) on
# base, 4-epoch full and 4-epoch LoRA checkpoints. One model per GPU (LLaDA GPU 0, Dream GPU 1);
# each GPU starts once run_epochs.sh has finished that model's LoRA quick checks.
# Order per model: Exp 2 -> wrong twin (code) -> audit (code) -> wrong twin (passage). Skips finished outputs.
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="$PWD/logs/.mpl"
py=../.venv/bin/python
CKPT=$PWD/checkpoints
FINAL=step-04196
exec 8>logs/run_exp345.lock
flock -n 8 || { echo "run_exp345 already active" >&2; exit 1; }

ckpt() {  # model label -> checkpoint path (empty for base)
    case $2 in base) echo "" ;; full4ep-$FINAL) echo "$CKPT/$1-full-main-4ep/$FINAL" ;;
        lora4ep-$FINAL) echo "$CKPT/$1-lora-main-4ep/$FINAL" ;; esac
}
LABELS="base full4ep-$FINAL lora4ep-$FINAL"

pipeline() {  # model gpu
    local model=$1 gpu=$2 label ck
    until grep -q "quick checks $model lora done" logs/run_epochs.log 2>/dev/null; do
        grep -q "\[$model\] LoRA training FAILED" logs/run_epochs.log 2>/dev/null && { echo "$(date) [$model] LoRA failed; Exp 2-5 only on base/full"; break; }
        sleep 120
    done
    export CUDA_VISIBLE_DEVICES=$gpu
    run() {  # name outfile cmd...
        local name=$1 outf=$2; shift 2
        [[ -f $outf ]] && { echo "$(date) [$model] $name exists"; return 0; }
        [[ $label != base && ! -e $ck ]] && { echo "$(date) [$model] $name skipped: no checkpoint $ck"; return 0; }
        echo "$(date) [$model] $name"
        "$@" > "logs/${name// /_}_${model}_$label.log" 2>&1 || echo "$(date) [$model] $name $label FAILED"
    }
    for label in full4ep-$FINAL lora4ep-$FINAL; do
        ck=$(ckpt $model $label)
        run "exp2" results/infill/$model/$label.meta.json \
            $py infill.py --model $model --checkpoint "$ck" --label $label --out results/infill/$model/$label.jsonl
        [[ -f results/infill/$model/$label.meta.json ]] && $py analyse_infill.py --pre results/infill/$model/base.jsonl \
            --post results/infill/$model/$label.jsonl --out results/infill/$model/summary_${label%%-*} \
            > logs/analyse_infill_${model}_$label.log 2>&1
    done
    for label in $LABELS; do
        ck=$(ckpt $model $label)
        run "wrong_twin code" results/wrong_twin/$model/${label}_code_p0.50.meta.json \
            $py wrong_twin.py --model $model ${ck:+--checkpoint "$ck"} --label $label --geometry code \
            --out-dir results/wrong_twin/$model
    done
    for label in $LABELS; do
        ck=$(ckpt $model $label)
        run "audit code" results/audit/$model/${label}_code.meta.json \
            $py audit.py --model $model ${ck:+--checkpoint "$ck"} --label $label --geometry code \
            --seeds 4 --rates 0.5,0.9 --per-stratum 128 --out-dir results/audit/$model
    done
    for label in $LABELS; do
        ck=$(ckpt $model $label)
        run "wrong_twin passage" results/wrong_twin/$model/${label}_passage_p0.50.meta.json \
            $py wrong_twin.py --model $model ${ck:+--checkpoint "$ck"} --label $label --geometry passage \
            --out-dir results/wrong_twin/$model
    done
    echo "$(date) [$model] pipeline done"
}
pipeline llada 0 & a=$!
pipeline dream 1 & b=$!
wait $a; wait $b
$py analyse_wrong_twin.py > logs/analyse_wrong_twin.log 2>&1
$py analyse_wrong_twin.py --hit decoded > logs/analyse_wrong_twin_decoded.log 2>&1
$py analyse_audit.py > logs/analyse_audit.log 2>&1
echo "$(date) run_exp345 finished"
