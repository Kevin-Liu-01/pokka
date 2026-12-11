#!/bin/bash -l
#SBATCH --job-name=pokka-v5-preflight-b200
#SBATCH --account=ca65
#SBATCH --partition=cs3
#SBATCH --qos=cs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=b200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=00:25:00
#SBATCH --output=/nobackup/autodelete/usr/bgubler7/pokka/multilingual25-v5-overlay/logs/preflight-b200-%j.log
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

mkdir -p "$V5_ROOT/logs" "$TORCHINDUCTOR_CACHE_DIR"
test -f "$V5_ROOT/CATALOG_COMPLETE"

run="$PWD/runs/v5-preflight-b200-$SLURM_JOB_ID"
mkdir -p "$run"
echo "PREFLIGHT_START job=$SLURM_JOB_ID run=$run"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# 400 steps (~45s steady + autotune) + 1 validation pass (step 400) + model export, then fast sample check.
.venv/bin/torchrun --standalone --nproc_per_node=4 training/train_v5.py \
  --run "$run" --data-root "$V5_ROOT" \
  --optimizer muon --lr 0.00028 --muon-lr 0.007 --warmup-steps 1500 \
  --steps 400 --local-batch-size 32 --frame-budget 65536 \
  --temp-alpha 0.6 --urdu-share-cap 1 \
  --eval-every 400 --eval-batches 2 \
  --sample-first 0 --sample-every 0 \
  --milestone-every 0 --pt-milestone-every 0 \
  --ckpt-every 1000 --log-every 25 --load-workers 8 \
  "$@"

echo "PREFLIGHT_SUMMARY:"
cat "$run/summary.json"
echo ""

# Verify end-to-end Prefix-LM CPU inference + PokkaV5Frontend + Mimi decode on first 8 probes (incl. EN/EN-US/EN-GB/EN-AU/EN-traps)
CUDA_VISIBLE_DEVICES="" .venv/bin/python -u -m pokka.train_lib.samples \
  --run "$run" --weights "$run/model.safetensors" --step 400 --limit 8 --max-frames 48

if [ -f "$run/samples/step-00000400/samples.json" ]; then
    .venv/bin/python - "$run/samples/step-00000400/samples.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
res = data["results"]
non_empty = [r for r in res if r.get("frames", 0) > 0]
peaks = [r.get("peak_before_gain", 0.0) for r in non_empty]
print(f"SAMPLES_CHECK total={len(res)} non_empty={len(non_empty)} min_peak={min(peaks) if peaks else 0:.4f} max_peak={max(peaks) if peaks else 0:.4f}")
assert len(non_empty) == len(res), f"Expected all {len(res)} samples non-empty, got {len(non_empty)}"
assert min(peaks) > 1e-4, f"Silent audio detected: min_peak={min(peaks)}"
PY
fi
