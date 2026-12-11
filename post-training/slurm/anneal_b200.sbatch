#!/bin/bash -l
#SBATCH --job-name=pokka-v5-anneal
#SBATCH --account=ca65
#SBATCH --partition=cs3
#SBATCH --qos=cs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=b200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=06:00:00
#SBATCH --signal=B:USR1@180
#SBATCH --output=/home/bgubler7/dev/pokka-h200/pocket-tts/runs/rc-multilingual25-v5-anneal/anneal-%j.log
set -euo pipefail
cd /home/bgubler7/dev/pokka-h200/pocket-tts
assets="${POKKA_V4_ASSETS_ROOT:-/nobackup/autodelete/usr/bgubler7/pokka/assets}"
export PYTHONPATH="$PWD:$assets/v4_pkgs${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
export PYTORCH_ALLOC_CONF=expandable_segments:True
export V5_ROOT=${V5_ROOT:-/nobackup/autodelete/usr/bgubler7/pokka/multilingual25-v5-overlay}
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$V5_ROOT/.inductor-cache}"
export POKKA_G2PW_MODEL_DIR="${POKKA_G2PW_MODEL_DIR:-$assets/g2pw/G2PWModel_1.1}"
export POKKA_G2PW_TOKENIZER_DIR="${POKKA_G2PW_TOKENIZER_DIR:-$assets/g2pw/bert-base-chinese}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ulimit -n 65536 || true

INIT_FROM=${1:-/home/bgubler7/dev/pokka-h200/pocket-tts/runs/rc-multilingual25-v5/latest.pt}
STEPS=${2:-30000}
shift $(( $# < 2 ? $# : 2 ))

run="$PWD/runs/rc-multilingual25-v5-anneal"
mkdir -p "$run" "$TORCHINDUCTOR_CACHE_DIR"

resume_args=()
if test -f "$run/latest.pt"; then resume_args=(--resume); fi

.venv/bin/torchrun --standalone --nproc_per_node=4 post-training/anneal.py \
  --run "$run" \
  --init-from "$INIT_FROM" \
  --init-from-ema \
  --config training/configs/anneal.yaml \
  --data-root "$V5_ROOT" \
  --optimizer muon --lr 0.000025 --muon-lr 0.0006 --warmup-steps 1000 \
  --steps "$STEPS" --eos-loss-weight 0.15 --input-latent-noise-std 0.10 \
  --ema-decay 0.9985 --min-vf-frames 40 --min-vf-penalty 0.25 \
  --local-batch-size 32 --frame-budget 65536 \
  --temp-alpha 0.6 --urdu-share-cap 1 \
  --eval-every 1250 --eval-batches 4 \
  --sample-first 2500 --sample-every 5000 \
  --milestone-every 5000 --ckpt-every 2500 --load-workers 4 \
  "${resume_args[@]}" \
  "$@"
