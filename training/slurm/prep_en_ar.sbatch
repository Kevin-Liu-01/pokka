#!/bin/bash -l
#SBATCH --job-name=pokka-v5-en-ar-prep
#SBATCH --account=ca65
#SBATCH --partition=m13h
#SBATCH --qos=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=/nobackup/autodelete/usr/bgubler7/pokka/multilingual25-v5-overlay/logs/en-ar-prep-%j.log
set -euo pipefail

V5_ROOT="${POKKA_V5_ROOT:-/nobackup/autodelete/usr/bgubler7/pokka/multilingual25-v5-overlay}"
mkdir -p "${V5_ROOT}/logs"
cd /home/bgubler7/dev/pokka-h200/pocket-tts

assets="${POKKA_V4_ASSETS_ROOT:-/nobackup/autodelete/usr/bgubler7/pokka/assets}"
nvidia_libs=$(.venv/bin/python -c 'import glob, os; print(":".join(sorted(set(os.path.dirname(p) for p in glob.glob(".venv/lib/python*/site-packages/nvidia/*/lib/*.so*")))))')
export LD_LIBRARY_PATH="${nvidia_libs}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PWD:$assets/v4_gpu_pkgs:$assets/v4_pkgs${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4

echo "=== Step 1: Speaker-level English accent classification (en-US / en-GB / en-AU) ==="
.venv/bin/python -u training/classify_en_accents.py \
  --out-dir "${V5_ROOT}" \
  --clips-per-voice 10 \
  --batch-size 64

echo "=== Step 2: Offline CATT-EO vocalization for unvocalized ar-MSA clips ==="
.venv/bin/python -u training/vocalize_ar_msa.py \
  --out "${V5_ROOT}/ar_msa_catt.json" \
  --batch-size 64

echo "=== EN_AR_PREP_COMPLETE ==="
