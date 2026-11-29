#!/usr/bin/env bash
# C4 pretraining MIA (ARM vs MDM, same data order) on GPUs 0-1 once the phase-2 jobs on those GPUs are done
# (the 12-epoch Dream run keeps GPU 2).
cd "$(dirname "$0")"
B=cyclic_pilot/benchmark
while pgrep -f "basin_pool.sh" > /dev/null; do sleep 300; done
while pgrep -f "e32-lora4ep" > /dev/null; do sleep 300; done
echo "$(date) starting run_c4_mia"
bash cyclic_pilot/pretrain_mia/run_c4_mia.sh
