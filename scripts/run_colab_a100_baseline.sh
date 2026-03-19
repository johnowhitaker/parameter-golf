#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ -f .venv/bin/activate ]]; then
  source .venv/bin/activate
fi

if [[ "${INSTALL_DEPS:-1}" == "1" ]]; then
  python3 -m pip install -q --upgrade pip
  python3 -m pip install -q sentencepiece huggingface-hub datasets tqdm
fi

export RUN_ID="${RUN_ID:-colab_a100_baseline}"
export DATA_PATH="${DATA_PATH:-./data/datasets/fineweb10B_sp1024}"
export TOKENIZER_PATH="${TOKENIZER_PATH:-./data/tokenizers/fineweb_1024_bpe.model}"
export VOCAB_SIZE="${VOCAB_SIZE:-1024}"

if [[ "${DOWNLOAD_DATA:-1}" == "1" ]]; then
  python3 data/cached_challenge_fineweb.py \
    --variant "sp${VOCAB_SIZE}" \
    --train-shards "${TRAIN_SHARDS:-1}"
fi

# Keep the reference architecture, but reduce the effective batch and runtime so
# a single A100 can produce a quick baseline in roughly five minutes.
export ITERATIONS="${ITERATIONS:-20000}"
export MAX_WALLCLOCK_SECONDS="${MAX_WALLCLOCK_SECONDS:-300}"
export TRAIN_BATCH_TOKENS="${TRAIN_BATCH_TOKENS:-131072}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-131072}"
export VAL_LOSS_EVERY="${VAL_LOSS_EVERY:-0}"
export TRAIN_LOG_EVERY="${TRAIN_LOG_EVERY:-50}"
export WARMUP_STEPS="${WARMUP_STEPS:-5}"

python3 - <<'PY'
import torch

print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device_name", torch.cuda.get_device_name(0))
PY

exec torchrun --standalone --nproc_per_node=1 train_gpt.py
