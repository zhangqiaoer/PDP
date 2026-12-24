#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RESULTS_ROOT="${PDP_RESULTS_ROOT:-$PROJECT_ROOT/results}"
PYTHON_BIN="${PYTHON_BIN:-python}"
GPU_ID="${GPU_ID:-0}"
PROMPT_LENGTHS="${PROMPT_LENGTHS:-4 8 10 12 14}"
RATE_ORDER="${RATE_ORDER:-0.7}"
TEACHER_CKPT="${TEACHER_CKPT:-$RESULTS_ROOT/modelsBase/mm_base-mosei-regression-me.pth}"
RUN_ROOT="${RUN_ROOT:-$RESULTS_ROOT/mosei_prompt_lengths}"
LOG_DIR="${LOG_DIR:-$RUN_ROOT/logs}"

mkdir -p "$RUN_ROOT" "$LOG_DIR"

if [[ ! -f "$TEACHER_CKPT" ]]; then
    echo "Teacher checkpoint not found: $TEACHER_CKPT" >&2
    exit 1
fi

cd "$PROJECT_ROOT"

for rate in $RATE_ORDER; do
    for plen in $PROMPT_LENGTHS; do
        rate_tag="r${rate}"
        run_dir="$RUN_ROOT/$rate_tag/p${plen}"
        model_dir="$run_dir/models"
        result_dir="$run_dir/results"
        log_file="$LOG_DIR/${rate_tag}_p${plen}.log"

        mkdir -p "$model_dir" "$result_dir"

        echo "===== Running MOSEI prompt_length=${plen} incomplete_data_rate=${rate} ====="
        echo "Teacher: $TEACHER_CKPT"
        echo "Models:  $model_dir"
        echo "Results: $result_dir"
        echo "Log:     $log_file"

        CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_BIN" run_mosei_prompt_length.py \
            --prompt_length_override "$plen" \
            --datasetName mosei \
            --teacherModel_save_path "$TEACHER_CKPT" \
            --incomplete_data_rate "$rate" \
            --missing_mode -1 \
            --model_save_dir "$model_dir" \
            --res_save_dir "$result_dir" \
            --gpu_ids 0 \
            2>&1 | tee "$log_file"

        echo "===== Finished MOSEI prompt_length=${plen} incomplete_data_rate=${rate} ====="
    done
done
