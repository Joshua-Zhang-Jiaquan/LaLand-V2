#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
round=$(dirname "$here")
v=$(dirname "$round")
pilot=$v/hl-cache-fe920d6
raw=$v/hl-pilot-fe920d6/raw
out=$round/${1:?attempt}
pin=${2:?panel release}
mkdir "$out"
exec > >(tee -a "$out/launch.log") 2>&1
scratch=$(mktemp -d)
trap 'rc=$?; echo "$rc $(date -u)" >"$out/exit"; rm -rf -- "$scratch"; exit "$rc"' EXIT
mark() { date -u; echo "$*" | tee "$out/status"; }
mark setup
export PYTHONPATH="$pilot/source:$pilot:$scratch/site"
export GPUS=8 NNODES=1 NODE_RANK=0 MASTER_PORT=29867 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_DEBUG=WARN
python -m pip install -q --no-index --no-deps --target "$scratch/site" "$v/runtime/wheels"/{pyahocorasick,tokenizers,pyarrow}-*.whl
cd "$pilot/source"
bash scripts/hl.sh hardware >"$out/hardware.log" 2>&1
python "$here/foundation.py" "$out" "$out/hardware.log"
mark "frozen endpoints 4K 16K"
mkdir "$out/dev"
torchrun --standalone --nnodes=1 --nproc-per-node=8 "$here/evaluate.py" "$round/panel" "$out/dev" "$v/hl-milestone-2000" "$pin" >"$out/dev.log" 2>&1
python "$here/evaluate.py" "$out/dev"
mark "migration 955"
cp -r "$pilot/store" "$scratch/store"
cp -r "$raw" "$scratch/raw"
torchrun --standalone --nnodes=1 --nproc-per-node=8 "$here/gradient.py" "$out" "$scratch/store" "$pilot/a05/low/step-00000954" >"$out/gradient.log" 2>&1
proof=$scratch
available=$(df -PB1 "$scratch" | awk 'NR==2{print $4}')
if ((available<360*1024*1024*1024)); then proof=$out; fi
configure() {
  key=$1
  case "$key" in
    A) variant=low; history=--no-history;;
    B) variant=slow; history=--no-history;;
    C) variant=slow; history=--history;;
    D) variant=iterative; history=--history;;
  esac
  common=(--size pilot --variant "$variant" "$history" --seed 42 --context 4096 --stride 8 --rounds 2
       --data "$scratch/store" --save-every 250 --steps 1250 --horizon 3815 --micro 8 --ce-chunk 512
       --foundation "$out/foundation/step-00000954")
}
phase() {
    local name=$1
    shift
    mark "$key $name"
    bash scripts/hl.sh "$name" "${common[@]}" "$@" >"$out/$key/$name.log" 2>&1
}
qualify() {
  configure "$1"
  mkdir -p "$out/$key" "$proof/$key"
  phase probe --out "$proof/$key/probe"
  phase profile --out "$proof/$key/profile" --probe "$proof/$key/probe"
  for kind in probe profile; do
    dir="$proof/$key/$kind"
    if [[ "$proof" != "$out" ]]; then
        mkdir "$out/$key/$kind"
        cp "$dir"/{run.json,receipt.json,train.jsonl,checkpoints.json} "$out/$key/$kind/"
    fi
    python "$here/verify.py" "$out/$key/$kind" "$kind" "$out/A/$kind"
  done
}
train_arm() {
  configure "$1"
  args=(--out "$out/$key/train" --probe "$proof/$key/probe" --profile "$proof/$key/profile")
  phase check "${args[@]}"
  phase train "${args[@]}"
  mark "$key verify"
  python "$here/verify.py" "$out/$key/train" train "$out/A/train"
  if [[ "$proof" == "$scratch" ]]; then rm -rf -- "$proof/$key"; fi
}
qualify A
qualify C
train_arm A
train_arm C
for k in B D; do qualify "$k"; train_arm "$k"; done
mark complete
