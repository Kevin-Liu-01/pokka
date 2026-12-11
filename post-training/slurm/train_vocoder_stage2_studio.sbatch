#!/bin/bash -l
#SBATCH --job-name=pokka-vocos-v2-s2
#SBATCH --account=ca65
#SBATCH --partition=cs3
#SBATCH --qos=cs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=b200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=320G
#SBATCH --time=04:00:00
#SBATCH --signal=B:USR1@180
#SBATCH --output=/home/bgubler7/dev/pokka-h200/pocket-tts/runs/rc-pokka-v5-vocoder-v2/logs/stage2-studio-%j.log
set -euo pipefail
cd /home/bgubler7/dev/pokka-h200/pocket-tts
assets="${POKKA_V4_ASSETS_ROOT:-/nobackup/autodelete/usr/bgubler7/pokka/assets}"
export PYTHONPATH="$PWD:$assets/v4_pkgs${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
export PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ulimit -n 65536 || true

INIT_CKPT=${1:-/nobackup/autodelete/usr/bgubler7/pokka/vocos-v2/stage1-d640-l10-la2/latest.pt}
STEPS=${2:-20000}
RUN_SUBDIR=${3:-stage2-studio-polish}
shift $(( $# < 3 ? $# : 3 ))

run="$PWD/runs/rc-pokka-v5-vocoder-v2/${RUN_SUBDIR}"
ckpt_dir="/nobackup/autodelete/usr/bgubler7/pokka/vocos-v2/${RUN_SUBDIR}"
studio_manifest="/nobackup/autodelete/usr/bgubler7/pokka/vocos-v2/studio_manifest"
mkdir -p "$run" "$ckpt_dir" "$PWD/runs/rc-pokka-v5-vocoder-v2/logs"

if ! test -f "$studio_manifest/manifest.json"; then
  .venv/bin/python training/build_studio_manifest.py --out-dir "$studio_manifest"
fi

resume_args=()
if test -f "$ckpt_dir/latest.pt"; then
  resume_args=(--resume)
else
  resume_args=(--init-ckpt "$INIT_CKPT")
fi

.venv/bin/torchrun --standalone --nproc_per_node=4 training/train_vocoder_v2.py \
  --run "$run" \
  --ckpt-dir "$ckpt_dir" \
  --manifest-dir "$studio_manifest" \
  --model-config "training/configs/model_mini_12l.yaml" \
  --mimi-weights "rc/assets/mimi.safetensors" \
  --dim 640 --num-layers 10 --mult 3 \
  --pre-kernel-size 3 --pre-right-pad 1 \
  --kernel-size 7 --block-right-pads "1,1,1,1,1,1,0,0,0,0" \
  --n-fft 960 --hop-length 240 --istft-lookahead-hops 2 \
  --lang-profile studio \
  --latent-jitter-std 0.12 --latent-jitter-prob 0.40 --latent-ar-rho 0.50 \
  --steps "$STEPS" --local-batch-size 32 \
  --train-frames 30 --warmup-frames 4 --tail-frames 2 \
  --start-prob 0.20 --end-prob 0.15 \
  --lr 5e-5 --min-lr 5e-6 --lr-warmup 500 --gan-start-step 0 \
  --lambda-mel 20.0 --lambda-stft 3.0 --lambda-phase 2.0 --lambda-fm 12.0 --lambda-adv 1.5 \
  --ema-decay 0.999 --num-workers 8 \
  --log-every 100 --eval-every 2000 --export-every 5000 --ckpt-every 5000 \
  "${resume_args[@]}" \
  "$@"
