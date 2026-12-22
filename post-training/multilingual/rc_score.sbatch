#!/bin/bash -l
#SBATCH --job-name=pokka-rc-score
# Pass --account=<slurm_account> on sbatch CLI or set SBATCH_ACCOUNT.
#SBATCH --partition=cs,cs2,cs3
#SBATCH --qos=cs
#SBATCH --array=0-9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=logs/score-%A_%a.log
set -euo pipefail

SCRATCH="${POKKA_SCRATCH_ROOT:-$PWD/scratch}"
WORK="$SCRATCH/multilingual-qwen"
PY="${POKKA_PYTHON:-${POKKA_REPO_ROOT:-$SLURM_SUBMIT_DIR}/.venv/bin/python}"
export PYTHONPATH="$WORK/score-pkgs:$WORK/pkgs:$WORK${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$SCRATCH/huggingface"
export POKKA_DATASET_CACHE="$HF_HOME/hub"
export TORCH_HOME="$SCRATCH/eval/torch_cache"
export WHISPER_CACHE="$WORK/whisper-cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export N_SHARDS=10

echo "Score shard $SLURM_ARRAY_TASK_ID host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)"
if [ "$#" -gt 0 ]; then
  "$PY" -u "$WORK/rc_transcribe_score.py" "$@"
else
  "$PY" -u "$WORK/rc_transcribe_score.py" "$WORK/bench-sync" "$WORK/out"
fi
