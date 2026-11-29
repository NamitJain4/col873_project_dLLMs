#!/usr/bin/env bash
# Queue after follow-up 2 (keeps both GPUs busy):
#  A+B. per GPU, independently (LLaDA GPU 0, Dream GPU 1): finish follow-up 2 (re-runs only missing
#       outputs), then for base / full4ep / lora4ep:
#       follow-up 3 transfer challenges, follow-up 5 association test, membership-inference suite
#  C. autoregressive control, Qwen2.5-7B (DREAM's initialisation, same tokenizer and token sequences):
#       4-epoch full fine-tune (FSDP over both GPUs, lr 2e-5), then 4-epoch LoRA (GPU 0, lr 1e-4) while
#       GPU 1 runs the MIA suite and association test on Qwen base and full; finally the same for LoRA
#  D. analyses
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="$PWD/logs/.mpl"
py=../.venv/bin/python
CKPT=$PWD/checkpoints
exec 8>logs/run_queue_fu.lock
flock -n 8 || { echo "run_queue_fu already active" >&2; exit 1; }


run() {  # tag outfile cmd...   (skips finished outputs)
    local tag=$1 outf=$2; shift 2
    [[ -f $outf ]] && return 0
    echo "$(date) $tag"
    "$@" > "logs/${tag// /_}.log" 2>&1 || echo "$(date) $tag FAILED"
}
ckpt_of() {  # model tag -> checkpoint path ("" for base)
    case $2 in base) echo "";; full4ep) echo "$CKPT/$1-full-main-4ep/step-04196";;
               lora4ep) echo "$CKPT/$1-lora-main-4ep/step-04196";; esac
}
label_of() { [[ $1 == base ]] && echo base || echo "$1-step-04196"; }

diffusion() {  # model gpu
    local model=$1 tag ck label
    # follow-up 2 first: wait for any running instance, then fill missing runs
    [[ $model == llada ]] && flock logs/run_fu2.lock true   # the original two-model run (LLaDA part)
    flock logs/run_fu2_$model.lock true
    ./run_fu2.sh $model >> logs/run_fu2.log 2>&1
    export CUDA_VISIBLE_DEVICES=$2
    for tag in base full4ep lora4ep; do
        ck=$(ckpt_of $model $tag); label=$(label_of $tag)
        run "transfer $model $label" results/transfer/$model/$label.meta.json \
            $py transfer.py --challenger $model ${ck:+--checkpoint "$ck"} --label $label --max-batch 128
        run "assoc $model $label" results/assoc/$model/$label.meta.json \
            $py assoc.py --model $model ${ck:+--checkpoint "$ck"} --label $label
    done
    for tag in base full4ep lora4ep; do
        ck=$(ckpt_of $model $tag); label=$(label_of $tag)
        run "mia $model $label" results/mia/$model/$label.meta.json \
            $py mia.py --model $model ${ck:+--checkpoint "$ck"} --label $label
    done
    echo "$(date) [$model] diffusion queue done"
}
[[ -f results/transfer/items.jsonl ]] || $py transfer.py --build-items > logs/transfer_items.log 2>&1
diffusion llada 0 & a=$!
diffusion dream 1 & b=$!
wait $a; wait $b

# C. autoregressive control
echo "$(date) waiting for the Qwen2.5-7B download"
until grep -q "^DONE" logs/download_qwen25.log; do sleep 60; done
Q=$CKPT/qwen25-full-main-4ep
if [[ ! -f $Q/step-04196/config.json ]]; then
    echo "$(date) qwen25 full fine-tune"
    $py -m torch.distributed.run --nproc_per_node 2 --master_port 29543 train.py --model qwen25 --method full \
        --design main --epochs 4 --out "$Q" > logs/train_qwen25_full_main_4ep.log 2>&1 \
        || echo "$(date) qwen25 full training FAILED"
fi
qlora() {
    local out=$CKPT/qwen25-lora-main-4ep
    export CUDA_VISIBLE_DEVICES=0
    if [[ ! -f $out/step-04196/adapter_config.json ]]; then
        echo "$(date) qwen25 LoRA fine-tune"
        $py train.py --model qwen25 --method lora --design main --epochs 4 --out "$out" \
            > logs/train_qwen25_lora_main_4ep.log 2>&1 || echo "$(date) qwen25 LoRA training FAILED"
    fi
}
qeval() {  # gpu tags...
    local gpu=$1 tag ck label; shift
    export CUDA_VISIBLE_DEVICES=$gpu
    for tag in "$@"; do
        ck=$(ckpt_of qwen25 $tag); label=$(label_of $tag)
        run "mia qwen25 $label" results/mia/qwen25/$label.meta.json \
            $py mia.py --model qwen25 ${ck:+--checkpoint "$ck"} --label $label
        run "assoc qwen25 $label" results/assoc/qwen25/$label.meta.json \
            $py assoc.py --model qwen25 ${ck:+--checkpoint "$ck"} --label $label
    done
}
qlora & a=$!
qeval 1 base full4ep & b=$!
wait $a; wait $b
qeval 0 lora4ep

# D. analyses
$py analyse_mia.py > logs/analyse_mia.log 2>&1
echo "$(date) run_queue_fu finished"
