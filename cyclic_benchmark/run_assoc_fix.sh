#!/usr/bin/env bash
# Re-run the association test on DREAM base (first attempt failed: slow tokenizer, fixed in assoc.py).
# Runs on GPU 1 as soon as DREAM's diffusion queue is done, unless the Qwen stage has already started
# (then it waits for the whole queue to finish), so it never shares a GPU with another job.
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
until grep -q "\[dream\] diffusion queue done" logs/run_queue_fu.log; do sleep 60; done
if grep -q "\[llada\] diffusion queue done" logs/run_queue_fu.log; then
    until grep -q "run_queue_fu finished" logs/run_queue_fu.log; do sleep 60; done
fi
[[ -f results/assoc/dream/base.meta.json ]] && exit 0
echo "$(date) assoc dream base (re-run)"
CUDA_VISIBLE_DEVICES=1 ../.venv/bin/python assoc.py --model dream --label base > logs/assoc_dream_base.log 2>&1 \
    && echo "$(date) assoc dream base done" || echo "$(date) assoc dream base FAILED"
