#!/usr/bin/env bash
# Sequential queue: (LLaDA full fine-tune already running) -> step 1 (Exp 1) -> rest of step 2.
cd "$(dirname "$0")"
TRAIN_PID=${1:?pid of running llada training launcher}
while kill -0 "$TRAIN_PID" 2>/dev/null; do sleep 30; done
if [[ -f checkpoints/llada-full-main/step-01049/config.json ]]; then
    echo "$(date) llada full fine-tune finished"
else
    echo "$(date) llada full fine-tune FAILED (no final checkpoint)"; exit 1
fi
bash run_exp1.sh >> logs/run_exp1.log 2>&1
echo "$(date) step 1 exited with $?"
bash run_exp2.sh >> logs/run_exp2.log 2>&1
echo "$(date) step 2 exited with $?"
