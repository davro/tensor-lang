#!/usr/bin/env bash
# Optional: build NCCL from source for multi-GPU --ddp. Not needed with one GPU.
#   bash tools/build_nccl.sh [destination]
set -euo pipefail

tag=v2.18.5-1                        # tested with CUDA 12.0 on two GTX 1080 Ti
dest=${1:-$HOME/.local/share/tensorlang/nccl}

command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: is the NVIDIA driver installed?"; exit 1; }
gpus=$(nvidia-smi -L | grep -c '^GPU ')
if [ "$gpus" -lt 2 ]; then
    echo "Found $gpus GPU. NCCL is only used with two or more, so there is nothing to build."
    exit 0
fi

nvcc=$(command -v nvcc) || { echo "nvcc not found: install the CUDA toolkit first."; exit 1; }
cuda_home=${CUDA_HOME:-$(dirname "$(dirname "$nvcc")")}

[ -d "$dest" ] || git clone --depth 1 --branch "$tag" https://github.com/NVIDIA/nccl "$dest"
make -C "$dest" -j8 src.build CUDA_HOME="$cuda_home"

echo
echo "Built. Add this to your environment:"
echo "  export TENSORLANG_NCCL_LIB=$dest/build/lib/libnccl.so.2"
