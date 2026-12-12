#!/bin/bash -l
#SBATCH --job-name=pokka-vocos-v2-studio-mf
# Pass --account=<slurm_account> on sbatch CLI or set SBATCH_ACCOUNT.
#SBATCH --partition=m9,m12,m8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=runs/rc-pokka-v5-vocoder-v2/logs/studio-manifest-%j.log
set -euo pipefail
cd "${POKKA_REPO_ROOT:-$SLURM_SUBMIT_DIR}"
assets="${POKKA_V4_ASSETS_ROOT:-${POKKA_SCRATCH_ROOT:-$PWD/scratch}/assets}"
export PYTHONPATH="$PWD:$assets/v4_pkgs${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$PWD/runs/rc-pokka-v5-vocoder-v2/logs" ${POKKA_SCRATCH_ROOT:-$PWD/scratch}/vocos-v2

.venv/bin/python training/build_studio_manifest.py \
  --out-dir ${POKKA_SCRATCH_ROOT:-$PWD/scratch}/vocos-v2/studio_manifest \
  --workers 16
