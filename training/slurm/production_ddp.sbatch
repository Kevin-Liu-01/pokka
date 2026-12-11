#!/bin/bash -l
#SBATCH --job-name=pokka-25lang-v5-ddp4
#SBATCH --account=ca65
#SBATCH --partition=cs3
#SBATCH --qos=cs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=b200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=1-00:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --output=/nobackup/autodelete/usr/bgubler7/pokka/multilingual25-v5-overlay/logs/production-ddp4-%j.log
set -euo pipefail
cd /home/bgubler7/dev/pokka-h200/pocket-tts
assets="${POKKA_V4_ASSETS_ROOT:-/nobackup/autodelete/usr/bgubler7/pokka/assets}"
export PYTHONPATH="$PWD:$assets/v4_pkgs${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
export PYTORCH_ALLOC_CONF=expandable_segments:True
export V5_ROOT=${V5_ROOT:-/nobackup/autodelete/usr/bgubler7/pokka/multilingual25-v5-overlay}
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$V5_ROOT/.inductor-cache}"
ulimit -n 65536 || true

export POKKA_G2PW_MODEL_DIR="${POKKA_G2PW_MODEL_DIR:-$assets/g2pw/G2PWModel_1.1}"
export POKKA_G2PW_TOKENIZER_DIR="${POKKA_G2PW_TOKENIZER_DIR:-$assets/g2pw/bert-base-chinese}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
run="$PWD/runs/rc-multilingual25-v5"
segment=${1:-1}
shift || true
extra_args=("$@")

mkdir -p "$run" "$V5_ROOT/logs" "$TORCHINDUCTOR_CACHE_DIR"
exec 9>"$run/training.lock"
flock -n 9 || { echo 'Another production trainer owns this run'; exit 1; }
test ! -f "$run/STOP"
test -f "$V5_ROOT/CATALOG_COMPLETE"

resume_args=()
if test -f "$run/latest.pt"; then resume_args=(--resume); fi
printf '%s\n' "$SLURM_JOB_ID" > "$run/current-job-id"

forward_stop() {
    local worker
    for worker in $(pgrep -P "$launcher" || true); do
        kill -USR1 "$worker" 2>/dev/null || true
    done
}
trap forward_stop USR1
.venv/bin/torchrun --standalone --nproc_per_node=4 training/train_v5.py \
  --run "$run" --data-root "$V5_ROOT" \
  --optimizer muon --lr 0.00028 --muon-lr 0.007 --warmup-steps 1500 \
  --steps 485000 --local-batch-size 32 --frame-budget 65536 \
  --temp-alpha 0.6 --urdu-share-cap 1 \
  --eval-every 1250 --eval-batches 4 \
  --sample-first 2500 --sample-every 5000 \
  --milestone-every 25000 --pt-milestone-every 50000 --load-workers 4 \
  "${resume_args[@]}" \
  "${extra_args[@]}" &
launcher=$!
while true; do
    status=0
    wait "$launcher" || status=$?
    if (( status <= 128 )) || ! kill -0 "$launcher" 2>/dev/null; then break; fi
done
(( status == 0 )) || exit "$status"

if test ! -f "$run/STOP" && [ "$segment" -lt 4 ]; then
    complete=$(.venv/bin/python -c 'import json,sys;print(int(json.load(open(sys.argv[1]))["complete"]))' "$run/summary.json")
    if [ "$complete" = 0 ]; then
        next_job=$(sbatch --parsable --dependency=afterok:$SLURM_JOB_ID training/slurm/production_ddp.sbatch "$((segment+1))" "${extra_args[@]}")
        printf '%s\n' "$next_job" > "$run/continuation-job-id"
        echo "CONTINUATION_QUEUED $next_job"
    fi
fi
