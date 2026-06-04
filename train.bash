#!/bin/bash
set -euo pipefail

# Example training script for the E3NN + CTGNN fusion model.
# Override these values from the shell to use your own dataset and hardware.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

DATA_PATH="${DATA_PATH:-data/hoipband}"
OUTDIR="${OUTDIR:-result/fusion-example}"
TASK="${TASK:-regression}"
DEVICE="${DEVICE:-cpu}"
USE_CUDA="${USE_CUDA:-0}"

EPOCHS="${EPOCHS:-1}"
BATCH_SIZE="${BATCH_SIZE:-2}"
WORKERS="${WORKERS:-0}"
LR="${LR:-0.001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.001}"
PRINT_FREQ="${PRINT_FREQ:-10}"

EXTRA_ARGS=()
if [[ "$USE_CUDA" == "1" ]]; then
    EXTRA_ARGS+=(--cuda)
fi

python main_fusion.py \
    --data-path "$DATA_PATH" \
    --outdir "$OUTDIR" \
    --task "$TASK" \
    --cache \
    --workers "$WORKERS" \
    --optim Adam \
    --lr "$LR" \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --weight-decay "$WEIGHT_DECAY" \
    --lr-milestones 100 200 \
    --device "$DEVICE" \
    --max-num-nbr 12 \
    --radius 8.0 \
    --e3nn-atom-fea-len 32 \
    --e3nn-n-conv 2 \
    --e3nn-h-fea-len 64 \
    --e3nn-n-h 1 \
    --e3nn-lmax 2 \
    --e3nn-num-radial 16 \
    --ctgnn-atom-fea-len 64 \
    --ctgnn-n-conv 3 \
    --ctgnn-h-fea-len 64 \
    --ctgnn-n-h 2 \
    --fusion-hidden-dims 128 64 \
    --fusion-dropout 0.1 \
    --print-freq "$PRINT_FREQ" \
    "${EXTRA_ARGS[@]}"

echo "Training completed. Results saved in: $OUTDIR"
