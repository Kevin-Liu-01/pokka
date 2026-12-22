#!/usr/bin/env bash
set -euo pipefail

# Compile Pokka CUDA kernels to forward-compatible sm_75 (Turing->Blackwell) PTX
# and gzip them for zero-dependency embedding in pokka-core.
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARCH="${POKKA_CUDA_ARCH:-compute_75}"

nvcc -ptx -O3 -arch="$ARCH" \
    -I"$DIR/kernels" \
    "$DIR/kernels/pokka_kernels.cu" \
    -o "$DIR/kernels.ptx"
gzip -9 -n -f "$DIR/kernels.ptx"

nvcc -ptx -O3 -arch="$ARCH" \
    -I"$DIR/kernels" \
    "$DIR/kernels/mimi.cu" \
    -o "$DIR/mimi.ptx"
gzip -9 -n -f "$DIR/mimi.ptx"

ls -lh "$DIR/kernels.ptx.gz" "$DIR/mimi.ptx.gz"
