#!/usr/bin/env bash
# Follow-up 2: does mask placement change the destination of a chain?
# Same hole count per cycle (k = 2 x code length, ~12 of ~62 content tokens), three placements:
#   span       contiguous run of k content tokens covering the whole code (offset drawn per cycle)
#   scattered  k positions uniform over all content
#   context    k positions uniform over non-code content (code stays visible)
# Wrong-twin paired design (both twins, chain and reset arms, one shared schedule per pair),
# greedy repair, 50 cycles, 64 pairs per exposure stratum (same pairs for all three placements).
# Usage: ./run_fu2.sh llada|dream   (LLaDA on GPU 0, DREAM on GPU 1; one lock per model).
# Batch: 384 for LLaDA; 192 for DREAM (its 152k vocabulary makes the float logits of 384 rows ~17 GB).
# Skips finished outputs.
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="$PWD/logs/.mpl"
py=../.venv/bin/python
CKPT=$PWD/checkpoints
model=${1:?usage: run_fu2.sh llada|dream}
case $model in llada) gpu=0; mb=384;; dream) gpu=1; mb=192;; *) echo "unknown model $model" >&2; exit 1;; esac
exec 9>logs/run_fu2_$model.lock
flock -n 9 || { echo "run_fu2 $model already active" >&2; exit 1; }
export CUDA_VISIBLE_DEVICES=$gpu
for spec in lora4ep:span full4ep:span lora4ep:scattered full4ep:scattered lora4ep:context full4ep:context \
            base:span base:scattered base:context; do
    IFS=: read -r tag geo <<< "$spec"
    if [[ $tag == base ]]; then label=base; ck=""; else label=$tag-step-04196; ck=$CKPT/$model-${tag%4ep}-main-4ep/step-04196; fi
    out=results/mask_geometry/$model/${label}_${geo}_k2x.meta.json
    [[ -f $out ]] && continue
    echo "$(date) [$model] mask_geometry $geo $label"
    $py wrong_twin.py --model $model ${ck:+--checkpoint "$ck"} --label $label --geometry $geo \
        --holes-per-code-token 2 --per-stratum 64 --max-batch $mb --out-dir results/mask_geometry/$model \
        > "logs/mask_geometry_${geo}_${model}_$label.log" 2>&1 || echo "$(date) [$model] $geo $label FAILED"
done
echo "$(date) [$model] fu2 done"
