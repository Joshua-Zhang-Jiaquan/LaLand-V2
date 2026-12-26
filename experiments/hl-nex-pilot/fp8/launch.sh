#!/usr/bin/env bash
# Run inside one dedicated allocation. Never write to the parent pilot directory.
set -euo pipefail
umask 077
out=${1:?new result directory}
pilot=${2:?pilot root}
raw=${3:?input directory}
wheels=${4:?offline wheel directory}
here=$(cd "$(dirname "$0")" && pwd)
mkdir "$out"
exec > >(tee -a "$out/launch.log") 2>&1
scratch=$(mktemp -d)
trap 'rc=$?; echo "$rc $(date -u)" > "$out/exit"; rm -rf -- "$scratch"; exit "$rc"' EXIT
mark(){ echo "$1" | tee "$out/status"; date -u; }
mark setup
export PYTHONPATH="$pilot/source:$pilot:$scratch/site"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_DEBUG=WARN
python -m pip install -q --no-index --no-deps --target "$scratch/site" "$wheels"/{pyahocorasick,tokenizers,pyarrow}-*.whl
cp -r "$pilot/store" "$scratch/store"
cp -r "$raw" "$scratch/raw"
cd "$pilot/source"
for arm in bf16 fp8; do
    mark "probe-$arm"
    mkdir "$out/probe-$arm"
    torchrun --standalone --nnodes=1 --nproc-per-node=8 "$here/screen.py" --probe "$arm" "$pilot" "$scratch/store" "$out/probe-$arm" > "$out/probe-$arm.log" 2>&1
    test "$(wc -l < "$out/probe-$arm/updates.jsonl")" -eq 1
done
for arm in bf16 fp8; do
    mark "$arm"
    mkdir "$out/$arm"
    torchrun --standalone --nnodes=1 --nproc-per-node=8 "$here/screen.py" "$arm" "$pilot" "$scratch/store" "$out/$arm" > "$out/$arm.log" 2>&1
done
python "$here/summarize.py" "$out" > "$out/report.tmp"
mv "$out/report.tmp" "$out/report.json"
mark complete
