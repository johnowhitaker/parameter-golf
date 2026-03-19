#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export INSTALL_DEPS="${INSTALL_DEPS:-0}"
export DOWNLOAD_DATA="${DOWNLOAD_DATA:-0}"
export TRAIN_SHARDS="${TRAIN_SHARDS:-1}"
export NUM_LAYERS="${NUM_LAYERS:-12}"
export MODEL_DIM="${MODEL_DIM:-448}"
export NUM_HEADS="${NUM_HEADS:-8}"
export NUM_KV_HEADS="${NUM_KV_HEADS:-4}"
export TRAIN_BATCH_TOKENS="${TRAIN_BATCH_TOKENS:-131072}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-131072}"
export MAX_WALLCLOCK_SECONDS="${MAX_WALLCLOCK_SECONDS:-180}"
export WARMUP_STEPS="${WARMUP_STEPS:-5}"
export TRAIN_LOG_EVERY="${TRAIN_LOG_EVERY:-50}"
export VAL_LOSS_EVERY="${VAL_LOSS_EVERY:-0}"
export MID_REPEAT_START="${MID_REPEAT_START:-4}"
export MID_REPEAT_END="${MID_REPEAT_END:-9}"
export MID_REPEAT_PASSES="${MID_REPEAT_PASSES:-2}"

run_variant() {
  local run_id="$1"
  local repeat_mode="$2"
  echo "=== ${run_id} (${repeat_mode}) ==="
  env \
    RUN_ID="$run_id" \
    MID_REPEAT_MODE="$repeat_mode" \
    bash scripts/run_colab_a100_baseline.sh
}

summarize_variant() {
  local run_id="$1"
  python3 - "$run_id" <<'PY'
import pathlib
import re
import sys

run_id = sys.argv[1]
log_path = pathlib.Path("logs") / f"{run_id}.txt"
text = log_path.read_text(encoding="utf-8")

exact = re.findall(r"final_int8_zlib_roundtrip_exact val_loss:([0-9.]+) val_bpb:([0-9.]+)", text)
steps = re.findall(r"step:(\d+)/\d+ train_loss:([0-9.]+) train_time:([0-9.]+)ms step_avg:([0-9.]+)ms", text)
size = re.findall(r"Serialized model int8\+zlib: ([0-9]+) bytes", text)
repeat = re.findall(r"mid_repeat:mode:([a-z]+) start:([0-9]+) end:([0-9]+) passes:([0-9]+)", text)

if not exact:
    raise SystemExit(f"missing final metric in {log_path}")

val_loss, val_bpb = exact[-1]
step, train_loss, train_time_ms, step_avg_ms = steps[-1] if steps else ("?", "?", "?", "?")
repeat_mode, start, end, passes = repeat[-1] if repeat else ("unknown", "?", "?", "?")
size_bytes = size[-1] if size else "?"

print(
    f"{run_id}\tmode={repeat_mode}\trange=[{start},{end})\tpasses={passes}\t"
    f"step={step}\ttrain_loss={train_loss}\tval_loss={val_loss}\tval_bpb={val_bpb}\t"
    f"step_avg_ms={step_avg_ms}\ttrain_time_ms={train_time_ms}\tint8_bytes={size_bytes}"
)
PY
}

run_variant "cmp_12l448_baseline" "none"
run_variant "cmp_12l448_layer_repeat" "layer"
run_variant "cmp_12l448_slice_repeat" "slice"

echo
echo "=== summary ==="
summarize_variant "cmp_12l448_baseline"
summarize_variant "cmp_12l448_layer_repeat"
summarize_variant "cmp_12l448_slice_repeat"
