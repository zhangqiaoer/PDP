#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RESULTS_ROOT="${PDP_RESULTS_ROOT:-$PROJECT_ROOT/results}"
GPU_ID="${GPU_ID:-0}"
RATE_ORDER="${RATE_ORDER:-0.4 0.5 0.6 0.7}"
TEACHER_CKPT="${TEACHER_CKPT:-$RESULTS_ROOT/modelsBase/mm_base-mosei-regression-me.pth}"
RUN_ROOT="${RUN_ROOT:-$RESULTS_ROOT/mosei_student_rates}"
LOG_DIR="${LOG_DIR:-$RUN_ROOT/logs}"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "$RUN_ROOT" "$LOG_DIR"

if [[ ! -f "$TEACHER_CKPT" ]]; then
    echo "Teacher checkpoint not found: $TEACHER_CKPT" >&2
    exit 1
fi

cd "$PROJECT_ROOT"

for rate in $RATE_ORDER; do
    rate_tag="r${rate}"
    model_dir="$RUN_ROOT/$rate_tag/models"
    result_dir="$RUN_ROOT/$rate_tag/results"
    log_file="$LOG_DIR/$rate_tag.log"

    mkdir -p "$model_dir" "$result_dir"

    echo "===== Running MOSEI Student incomplete_data_rate=${rate} ====="
    echo "Teacher: $TEACHER_CKPT"
    echo "Models:  $model_dir"
    echo "Results: $result_dir"
    echo "Log:     $log_file"

    CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_BIN" run_ts2.py \
        --datasetName mosei \
        --teacherModel_save_path "$TEACHER_CKPT" \
        --incomplete_data_rate "$rate" \
        --missing_mode -1 \
        --model_save_dir "$model_dir" \
        --res_save_dir "$result_dir" \
        --gpu_ids 0 \
        2>&1 | tee "$log_file"

    echo "===== Finished MOSEI Student incomplete_data_rate=${rate} ====="
done
