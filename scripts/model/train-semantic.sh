#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
SPLITS_DIR="${SPLITS_DIR:-data/processed/splits}"
PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_DIR="${OUTPUT_DIR:-results/autoencoder-semantic}"
PLOT_AFTER_TRAINING="${PLOT_AFTER_TRAINING:-1}"
DEVICE="${DEVICE:-auto}"
if [[ "$PYTHON_BIN" == "python" && -x "$ROOT_DIR/.venv-amd/bin/python" ]]; then
    PYTHON_BIN="$ROOT_DIR/.venv-amd/bin/python"
fi

"$PYTHON_BIN" -m source.train \
    --mode semantic \
    --device "$DEVICE" \
    --splits-dir "$SPLITS_DIR" \
    --output-dir "$OUTPUT_DIR" \
    "$@"

if [[ "$PLOT_AFTER_TRAINING" == "1" ]]; then
    "$PYTHON_BIN" -m source.plot_training \
        --results-dir "$OUTPUT_DIR" \
        --splits-dir "$SPLITS_DIR" \
        --test-samples "${TEST_SAMPLES:-12}"
fi
