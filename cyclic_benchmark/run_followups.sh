#!/usr/bin/env bash
# Follow-ups 1 (when does the effect emerge?) and 4 (does the decoder create the attractors?).
# One model per GPU (LLaDA GPU 0, Dream GPU 1). Skips finished outputs.
#  A. emergence, every saved checkpoint not yet measured:
#     one-pass full (lr 1e-5) steps 105/262/524[/1049], 4-epoch full and LoRA steps 2098/3147[/1049]:
#     masked-code score (swap_control own/withheld), exact one-shot at intact context (infill r=0),
#     and the blind audit at the fixed operating point p=0.5 (cycling, 50 cycles, 4 seeds, 128 pairs/stratum)
#  B. decoder sensitivity: wrong-twin chains with temperature-1 draws, same mask schedules and budgets
#     as the greedy runs (code geometry: base/full/LoRA; passage geometry: full/LoRA)
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="$PWD/logs/.mpl"
py=../.venv/bin/python
CKPT=$PWD/checkpoints
exec 9>logs/run_followups.lock
flock -n 9 || { echo "run_followups already active" >&2; exit 1; }

pipeline() {  # model gpu
    local model=$1 gpu=$2 s label ck m
    export CUDA_VISIBLE_DEVICES=$gpu
    run() {  # name outfile cmd...
        local name=$1 outf=$2; shift 2
        [[ -f $outf ]] && return 0
        echo "$(date) [$model] $name $label"
        "$@" > "logs/${name}_${model}_$label.log" 2>&1 || echo "$(date) [$model] $name $label FAILED"
    }
    # A1: cheap measures first
    for s in 00105 00262 00524; do
        label=full1p-step-$s; ck=$CKPT/$model-full-main/step-$s
        run swap results/infill/$model/swap_$label.jsonl $py swap_control.py --model $model --checkpoint "$ck" \
            --label $label --out results/infill/$model/swap_$label.jsonl
        run infill_r0 results/infill/$model/r0_$label.meta.json $py infill.py --model $model --checkpoint "$ck" \
            --label $label --rates 0 --n-stochastic 8 --out results/infill/$model/r0_$label.jsonl
    done
    for m in full lora; do for s in 02098 03147; do
        label=${m}4ep-step-$s; ck=$CKPT/$model-$m-main-4ep/step-$s
        run infill_r0 results/infill/$model/r0_$label.meta.json $py infill.py --model $model --checkpoint "$ck" \
            --label $label --rates 0 --n-stochastic 8 --out results/infill/$model/r0_$label.jsonl
    done; done
    # A2: cyclic detection at the fixed operating point
    for spec in full-main:full1p:00262 full-main:full1p:00524 full-main:full1p:01049 \
                full-main-4ep:full4ep:01049 full-main-4ep:full4ep:02098 full-main-4ep:full4ep:03147 \
                lora-main-4ep:lora4ep:01049 lora-main-4ep:lora4ep:02098 lora-main-4ep:lora4ep:03147; do
        IFS=: read -r dir tag s <<< "$spec"
        label=$tag-step-$s; ck=$CKPT/$model-$dir/step-$s
        run audit results/audit/$model/${label}_code.meta.json $py audit.py --model $model --checkpoint "$ck" \
            --label $label --geometry code --seeds 4 --rates 0.5 --per-stratum 128 --out-dir results/audit/$model
    done
    # B: decoder sensitivity (temperature-1 draws)
    for spec in code:base code:full4ep code:lora4ep passage:full4ep passage:lora4ep; do
        IFS=: read -r geo tag <<< "$spec"
        if [[ $tag == base ]]; then label=base; ck=""; else label=$tag-step-04196; ck=$CKPT/$model-${tag%4ep}-main-4ep/step-04196; fi
        run "wrong_twin_T1_$geo" results/wrong_twin/$model/${label}_${geo}_p0.50_T1.meta.json \
            $py wrong_twin.py --model $model ${ck:+--checkpoint "$ck"} --label $label --geometry $geo \
            --temperature 1 --out-dir results/wrong_twin/$model
    done
    echo "$(date) [$model] follow-ups done"
}
pipeline llada 0 & a=$!
pipeline dream 1 & b=$!
wait $a; wait $b
$py analyse_audit.py > logs/analyse_audit.log 2>&1
$py analyse_emergence.py > logs/analyse_emergence.log 2>&1
$py analyse_wrong_twin.py > logs/analyse_wrong_twin.log 2>&1
$py analyse_wrong_twin.py --hit decoded > logs/analyse_wrong_twin_decoded.log 2>&1
echo "$(date) run_followups finished"
