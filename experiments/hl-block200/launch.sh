#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
root=$(dirname "$PWD")
out="$root/run"
mkdir -p "$out"
sha256sum --check --quiet files.sha256
test ! -e "$root/pause"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NCCL_DEBUG=WARN
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export STOP_EPOCH=$(( $(date +%s) + 46*3600 ))
unset MASTER_ADDR MASTER_PORT RANK WORLD_SIZE LOCAL_RANK PET_NNODES PET_NODE_RANK PET_NPROC_PER_NODE PET_MASTER_PORT PET_MASTER_ADDR
exec 9>"$out/worker.lock"
flock -n 9
echo starting >"$out/status"
torchrun --standalone --nnodes=1 --nproc-per-node=8 --max-restarts=0 train.py "$root" "$out" 2>&1 | tee -a "$out/worker.log"
