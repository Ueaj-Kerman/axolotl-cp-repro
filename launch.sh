#!/usr/bin/env bash
# Wrapper that exports Accelerate CP env vars BEFORE any python import,
# then torchruns repro.py on nproc-per-node = cp size.
#
# Usage:
#   ./launch.sh 1                       # cp=1, single GPU
#   ./launch.sh 2 batch_ring            # cp=2, bug config
#   ./launch.sh 2 varlen_llama3         # cp=2, fix config
set -euo pipefail

CP=${1:-1}
RING=${2:-}
MAX_STEPS=${MAX_STEPS:-5}
DATA_PATH=${DATA_PATH:-data/packed.pt}  # set to data/packed_single.pt for no-boundary control

# Accelerate's ParallelismConfig defaults are read from these the first time
# Accelerator() is constructed. Axolotl's own launcher sets them too.
export PARALLELISM_CONFIG_CP_SIZE="$CP"
export PARALLELISM_CONFIG_DP_SHARD_SIZE=1
export PYTHONUNBUFFERED=1
# Axolotl telemetry ships on by default and the 0.16.x wheel has a missing
# whitelist.yaml bug; disable to avoid spurious errors at import time.
export AXOLOTL_DO_NOT_TRACK=1

if [[ "$CP" -eq 1 ]]; then
    exec uv run python repro.py --cp 1 --max-steps "$MAX_STEPS" --data "$DATA_PATH"
else
    if [[ -z "$RING" ]]; then
        echo "usage: $0 2 <batch_ring|varlen_llama3>" >&2
        exit 2
    fi
    exec uv run torchrun --nproc-per-node="$CP" --master-port=29500 \
        repro.py --cp "$CP" --ring "$RING" --max-steps "$MAX_STEPS" --data "$DATA_PATH"
fi
