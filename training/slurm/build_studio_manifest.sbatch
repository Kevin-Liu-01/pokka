#!/bin/bash -l
#SBATCH --job-name=pokka-vocos-v2-studio-mf
#SBATCH --account=ca65
#SBATCH --partition=m9,m12,m8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/home/bgubler7/dev/pokka-h200/pocket-tts/runs/rc-pokka-v5-vocoder-v2/logs/studio-manifest-%j.log
set -euo pipefail
cd /home/bgubler7/dev/pokka-h200/pocket-tts
assets="${POKKA_V4_ASSETS_ROOT:-/nobackup/autodelete/usr/bgubler7/pokka/assets}"
export PYTHONPATH="$PWD:$assets/v4_pkgs${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$PWD/runs/rc-pokka-v5-vocoder-v2/logs" /nobackup/autodelete/usr/bgubler7/pokka/vocos-v2

.venv/bin/python training/build_studio_manifest.py \
  --out-dir /nobackup/autodelete/usr/bgubler7/pokka/vocos-v2/studio_manifest \
  --workers 16
