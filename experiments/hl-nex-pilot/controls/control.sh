#!/usr/bin/env bash
# Run in a new directory. The parent pilot is read only.
set -euo pipefail
umask 077
out=${1:?fresh output}
pilot=${2:?pilot root}
raw=${3:?input directory}
wheels=${4:?wheel directory}
here=$(cd "$(dirname "$0")" && pwd)
mkdir "$out"
exec > >(tee -a "$out/launch.log") 2>&1
mark() { date -u; echo "$1" | tee "$out/status"; }
scratch=$(mktemp -d)
trap 'rc=$?; echo "$rc $(date -u)" > "$out/exit"; rm -rf -- "$scratch"; exit "$rc"' EXIT
mark setup
export PYTHONPATH="$pilot/source:$pilot:$scratch/site"
export GPUS=8 NNODES=1 NODE_RANK=0 MASTER_PORT=29867 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_DEBUG=WARN
python -m pip install -q --no-index --no-deps --target "$scratch/site" "$wheels"/{pyahocorasick,tokenizers,pyarrow}-*.whl
cd "$pilot/source"
bash scripts/hl.sh hardware >"$out/hardware.log" 2>&1
python "$here/prepare.py" "$out"
cp -r "$pilot/store" "$scratch/store"
cp -r "$raw" "$scratch/raw"
score() {
    mark "evaluate $1"
    mkdir "$out/$1"
    torchrun --standalone --nnodes=1 --nproc-per-node=8 "$here/score.py" "$2" "$scratch/store" "$out/$1" >"$out/$1.log" 2>&1
}
score hl1250 "$pilot/a05/iterative/step-00001250"
common=(--size pilot --variant low --no-history --seed 42 --context 4096 --stride 8 --rounds 2
    --data "$scratch/store" --save-every 250 --steps 1250 --horizon 3815 --micro 16 --ce-chunk 4096
    --defer-sync --scan-group 16 --scan-tile 32 --activation-gib 38 --min-power 8 --ce-live-gib 54
    --foundation "$out/foundation/step-00000954")
phase() {
    local name=$1
    shift
    mark "low $name"
    bash scripts/hl.sh "$name" "${common[@]}" "$@" >"$out/$name.log" 2>&1
}
phase probe --out "$out/probe"
phase profile --out "$out/profile" --probe "$out/probe"
proof=(--out "$out/low" --probe "$out/probe" --profile "$out/profile")
phase check "${proof[@]}"
phase train "${proof[@]}"
score low1250 "$out/low/step-00001250"
if [[ -f "$pilot/a06/I/iterative/step-00001500/complete.json" ]]; then
    score hl1500 "$pilot/a06/I/iterative/step-00001500"
fi
mark complete
