#!/usr/bin/env bash
# Stop training runs, the C4 study and its downloads; leave the Qwen-instruct bias scorer alone.
for pat in "run_seed_ablations.sh" "c4_after_phase2.sh" "run_c4_mia.sh" "train.py --model" "why_mia.py --model dream --label lora4ep-uniform-s1" \
           "why_mia.py --model dream --label lora4ep-suffix-s1" "why_mia.py --model llada --label lora4ep-suffix-s0" \
           "download_c4.py" "download_ckpt.py" "tokenize_c4.py" "fetch_ranges.py"; do
    for p in $(pgrep -f -- "$pat"); do kill "$p" 2>/dev/null; done
done
sleep 5
for p in $(pgrep -f "curl -s -L"); do kill "$p" 2>/dev/null; done
