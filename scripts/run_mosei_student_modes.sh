#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RESULTS_ROOT="${PDP_RESULTS_ROOT:-$PROJECT_ROOT/results}"
GPU_ID="${GPU_ID:-0}"
MODE_ORDER="${MODE_ORDER:-3 4 5}"
TEACHER_CKPT="${TEACHER_CKPT:-$RESULTS_ROOT/modelsBase/mm_base-mosei-regression-me.pth}"
RUN_ROOT="${RUN_ROOT:-$RESULTS_ROOT/mosei_student_modes}"
LOG_DIR="${LOG_DIR:-$RUN_ROOT/logs}"

mkdir -p "$RUN_ROOT" "$LOG_DIR"

if [[ ! -f "$TEACHER_CKPT" ]]; then
    echo "Teacher checkpoint not found: $TEACHER_CKPT" >&2
    exit 1
fi

cd "$PROJECT_ROOT"

for mode in $MODE_ORDER; do
    model_dir="$RUN_ROOT/mode${mode}/models"
    result_dir="$RUN_ROOT/mode${mode}/results"
    log_file="$LOG_DIR/mode${mode}.log"

    mkdir -p "$model_dir" "$result_dir"

    echo "===== Running MOSEI Student missing_mode=${mode} ====="
    echo "Teacher: $TEACHER_CKPT"
    echo "Models:  $model_dir"
    echo "Results: $result_dir"
    echo "Log:     $log_file"

    CUDA_VISIBLE_DEVICES="$GPU_ID" python run_ts2.py \
        --datasetName mosei \
        --teacherModel_save_path "$TEACHER_CKPT" \
        --missing_mode "$mode" \
        --model_save_dir "$model_dir" \
        --res_save_dir "$result_dir" \
        --gpu_ids 0 \
        2>&1 | tee "$log_file"

    echo "===== Finished MOSEI Student missing_mode=${mode} ====="
done
