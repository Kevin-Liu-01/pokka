#!/bin/bash -l
#SBATCH --job-name=pokka-mini-v5
#SBATCH --account=ca65
#SBATCH --partition=m13h
#SBATCH --qos=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=384G
#SBATCH --time=06:00:00
#SBATCH --signal=B:USR1@180
#SBATCH --output=/home/bgubler7/dev/pokka-h200/pocket-tts/runs/rc-pokka-mini-v5/logs/mini-v5-%j.log
set -euo pipefail
cd /home/bgubler7/dev/pokka-h200/pocket-tts
assets="${POKKA_V4_ASSETS_ROOT:-/nobackup/autodelete/usr/bgubler7/pokka/assets}"
export PYTHONPATH="$PWD:$assets/v4_pkgs${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
export PYTORCH_ALLOC_CONF=expandable_segments:True
export NCCL_IB_DISABLE=1 NCCL_NVLS_ENABLE=0
export V5_ROOT=${V5_ROOT:-/nobackup/autodelete/usr/bgubler7/pokka/multilingual25-v5-overlay}
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$V5_ROOT/.inductor-cache}"
export POKKA_G2PW_MODEL_DIR="${POKKA_G2PW_MODEL_DIR:-$assets/g2pw/G2PWModel_1.1}"
export POKKA_G2PW_TOKENIZER_DIR="${POKKA_G2PW_TOKENIZER_DIR:-$assets/g2pw/bert-base-chinese}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ulimit -n 65536 || true

LAYERS=${1:-12}
STEPS=${2:-50000}
CFG=${3:-1.9}
TEACHER=${4:-/home/bgubler7/dev/pokka-h200/pocket-tts/runs/rc-multilingual25-v5-anneal/model.safetensors}
shift $(( $# < 4 ? $# : 4 ))

run="$PWD/runs/rc-pokka-mini-v5/mini-v5-${LAYERS}l"
mkdir -p "$run" "$PWD/runs/rc-pokka-mini-v5/logs" "$TORCHINDUCTOR_CACHE_DIR"

resume_args=()
if test -f "$run/latest.pt"; then resume_args=(--resume); fi

.venv/bin/torchrun --standalone --nproc_per_node=4 post-training/distill_mini.py \
  --run "$run" \
  --config training/configs/anneal.yaml \
  --student-model-config "training/configs/model_mini_${LAYERS}l.yaml" \
  --teacher-model-config "training/configs/model_421m.yaml" \
  --teacher-weights "$TEACHER" \
  --data-root "$V5_ROOT" \
  --distill-cfg-coef "$CFG" --eos-distill-weight 0.005 --input-latent-noise-std 0.10 \
  --min-vf-frames 40 --min-vf-penalty 0.25 \
  --optimizer muon --lr 0.0004 --muon-lr 0.008 --warmup-steps 500 \
  --steps "$STEPS" --local-batch-size 32 --frame-budget 65536 \
  --temp-alpha 0.6 --en-boost 1.20 \
  --eval-every 2000 --eval-batches 4 \
  --milestone-every 10000 --ckpt-every 2000 --load-workers 4 \
  "${resume_args[@]}" \
  "$@"
