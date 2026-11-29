#!/usr/bin/env bash
# GPU 3 queue (reprioritised): finish running estimator job, key estimator checks, then bias scoring.
set -uo pipefail
cd "$(dirname "$0")"
while pgrep -f "why_mia.py --model dream --label base" > /dev/null; do sleep 60; done
C=checkpoints
(cd cyclic_pilot/benchmark && ./run_why.sh 3 dream:lora4ep-04196:$C/dream-lora-main-4ep/step-04196 \
    qwen25:lora4ep-04196:$C/qwen25-lora-main-4ep/step-04196 qwen25:base:base)
(cd why_bias && ./run_bias.sh 3)
(cd cyclic_pilot/benchmark && ./run_why.sh 3 llada:base:base llada:lora4ep-04196:$C/llada-lora-main-4ep/step-04196)
echo "$(date) gpu3 queue done"
