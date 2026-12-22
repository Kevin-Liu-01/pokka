#!/bin/bash -l
#SBATCH --job-name=pokka-qwen-bench
# Pass --account=<slurm_account> on sbatch CLI or set SBATCH_ACCOUNT.
#SBATCH --partition=cs,cs2,cs3
#SBATCH --qos=cs
#SBATCH --array=0-9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:25:00
#SBATCH --output=logs/qwen-%A_%a.log
set -euo pipefail

LANG_LIST=(zh en ja ko de fr ru pt es it)
LANG="${LANG_LIST[$SLURM_ARRAY_TASK_ID]}"

SCRATCH="${POKKA_SCRATCH_ROOT:-$PWD/scratch}"
WORK="$SCRATCH/multilingual-qwen"
PY="${POKKA_PYTHON:-${POKKA_REPO_ROOT:-$SLURM_SUBMIT_DIR}/.venv/bin/python}"
export PYTHONPATH="$WORK/pkgs:$WORK${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$SCRATCH/huggingface"
export POKKA_DATASET_CACHE="$HF_HOME/hub"
export POKKA_MULTILINGUAL_ROOT="$WORK/out"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export LANGS="$LANG"

echo "Task $SLURM_ARRAY_TASK_ID lang=$LANG host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)"
"$PY" -u "$WORK/generate_qwen_rc.py" 470 1470 2470
