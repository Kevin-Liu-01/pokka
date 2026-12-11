#!/bin/bash -l
#SBATCH --job-name=pokka-v5-pack
#SBATCH --account=ca65
#SBATCH --partition=m9,m12,m8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/home/bgubler7/pokka-dataset-v5/consolidate-%j.log
set -euo pipefail

SRC_ROOT="${1:-/nobackup/autodelete/usr/bgubler7/pokka/multilingual25-v5-overlay}"
OUT_ROOT="${2:-/home/bgubler7/pokka-dataset-v5}"
NUM_SHARDS="${3:-100}"

mkdir -p "$OUT_ROOT"
cd /home/bgubler7/dev/pokka-h200/pocket-tts
assets="${POKKA_V4_ASSETS_ROOT:-/nobackup/autodelete/usr/bgubler7/pokka/assets}"
export PYTHONPATH="$PWD:$assets/v4_pkgs${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
ulimit -n 65536 || true

echo "=== Read-only consolidation: $SRC_ROOT -> $OUT_ROOT ($NUM_SHARDS fp16 shards) ==="
.venv/bin/python -u training/consolidate_dataset.py \
  --src-root "$SRC_ROOT" \
  --out-root "$OUT_ROOT" \
  --num-shards "$NUM_SHARDS" \
  --workers 8 \
  --verify-samples 300
