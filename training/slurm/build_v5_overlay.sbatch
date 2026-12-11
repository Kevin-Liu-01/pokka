#!/bin/bash -l
#SBATCH --job-name=pokka-v5-overlay
#SBATCH --account=ca65
#SBATCH --partition=m13h,m13l
#SBATCH --qos=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=44
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=/nobackup/autodelete/usr/bgubler7/pokka/multilingual25-v5-overlay/logs/overlay-%j.log
set -euo pipefail

V5_ROOT="${POKKA_V5_ROOT:-/nobackup/autodelete/usr/bgubler7/pokka/multilingual25-v5-overlay}"
mkdir -p "${V5_ROOT}/logs"
cd /home/bgubler7/dev/pokka-h200/pocket-tts

assets="${POKKA_V4_ASSETS_ROOT:-/nobackup/autodelete/usr/bgubler7/pokka/assets}"
nvidia_libs=$(.venv/bin/python -c 'import glob, os; print(":".join(sorted(set(os.path.dirname(p) for p in glob.glob(".venv/lib/python*/site-packages/nvidia/*/lib/*.so*")))))')
export LD_LIBRARY_PATH="${nvidia_libs}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PWD:$assets/v4_gpu_pkgs:$assets/v4_pkgs${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
export NCCL_IB_DISABLE=1 NCCL_NVLS_ENABLE=0
export POKKA_G2PW_MODEL_DIR="${POKKA_G2PW_MODEL_DIR:-$assets/g2pw/G2PWModel_1.1}"
export POKKA_G2PW_TOKENIZER_DIR="${POKKA_G2PW_TOKENIZER_DIR:-$assets/g2pw/bert-base-chinese}"
export POKKA_G2PW_DEVICE="cuda"
export POKKA_G2PW_BATCH_SIZE="512"
export POKKA_ZH_WORKERS_PER_GPU="4"

echo "=== Preflight: verify v5 tokenizer pin + g2pW CUDAExecutionProvider ==="
.venv/bin/python -u -c '
import torch
from pokka.frontend import PokkaV5Frontend
fe = PokkaV5Frontend(g2p_backend="g2pw")
out = fe.encode_batch("zh", ["你好世界", "银行行长走过人行道，看见两行整齐的自行车。"])
prov = fe._converter.session_g2pw.get_providers()
print("V5_G2PW_PREFLIGHT_OK gpus=", torch.cuda.device_count(), "providers=", prov, "lens=", [len(x) for x in out], flush=True)
assert "CUDAExecutionProvider" in prov, f"Expected CUDAExecutionProvider, got {prov}"
'

echo "=== Building read-only V5_ROOT token overlay ==="
.venv/bin/python -u training/build_overlay.py \
  --out-root "${V5_ROOT}" \
  --en-accent-preds "${V5_ROOT}/en-accent-preds.json" \
  --ar-msa-catt "${V5_ROOT}/ar_msa_catt.json" \
  --workers "${SLURM_CPUS_PER_TASK:-64}"

echo "=== End-to-end V5 Cache + Sampler + Dropout validation ==="
ulimit -n 65536 || true
.venv/bin/python -u training/validate_overlay.py --v5-root "${V5_ROOT}" --compute-moments
