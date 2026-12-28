#!/bin/bash

set -e
cd "$(dirname "$0")"

if (( $# > 1 )) || [[ "${1-7b}" != "7b" ]]; then
    echo "Usage: bash run.sh [7b]" >&2
    exit 2
fi
model_name="LLaVA-v1.5-7b"

echo "Training SARE on $model_name"

python src/exec/unlearn_model.py \
    --config-file configs/config.json \
    --overall.model_name="$model_name" \
    --unlearn.lr=1e-5 \
    --overall.seed=1001 \
    --unlearn.max_steps=-1

echo "Finished training SARE on $model_name"
