#!/usr/bin/env bash
# One arm per invocation. Run only after reviewing the 4K comparisons and distance diagnostics.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
z=$(dirname "$here")
v=$(dirname "$z")
pilot="$v/hl-cache-fe920d6"
key=${1:?A B C D}
case "$key" in
  A) variant=low; history=--no-history;;
  B) variant=slow; history=--no-history;;
  C) variant=slow; history=--history;;
  D) variant=iterative; history=--history;;
  *) exit 2;;
esac
tag=${2:?fresh attempt}
[[ "$tag" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
out="$z/$tag-$key"
cd "$z"
sha256sum --check training.sha256
mkdir "$out"
scratch=$(mktemp -d)
trap 'rc=$?; echo "$rc $(date -u)" >"$out/exit"; rm -rf -- "$scratch"; exit "$rc"' EXIT
export PYTHONPATH="$pilot/source:$pilot:$scratch/site"
export GPUS=8 NNODES=1 NODE_RANK=0 MASTER_PORT=29867 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_DEBUG=WARN
python -m pip install -q --no-index --no-deps --target "$scratch/site" "$v/runtime/wheels"/{pyahocorasick,tokenizers,pyarrow}-*.whl
cd "$pilot/source"
bash scripts/hl.sh hardware >"$out/hardware.log" 2>&1
python "$here/stage16.py" setup "$out" "$key" "$out/hardware.log"
common=(--size pilot --variant "$variant" "$history" --seed 42 --context 16384 --stride 8 --rounds 2
  --data "$z/store" --save-every 250 --horizon 3815 --micro 1 --ce-chunk 512
  --foundation "$out/foundation/step-00000954" --parent "$out/parent/step-00001250" --extension "$z/extension.json")
phase() {
  local action=$1
  shift
  echo "$action $stop" | tee "$out/status"
  bash scripts/hl.sh "$action" "${common[@]}" --steps "$stop" "$@" >"$out/$action-$stop.log" 2>&1
}
validate() {
  python "$here/stage16.py" validate "$out/$1" "$2" | tee -a "$out/verified.log"
}
stop=1252
phase probe --out "$out/probe"
validate probe "$stop"
stop=1370
phase profile --out "$out/profile" --probe "$out/probe"
validate profile "$stop"
args=(--out "$out/train" --profile "$out/profile" --probe "$out/probe")
resume=()
for stop in 1282 1314 1346 1378; do
  phase check "${args[@]}" "${resume[@]}"
  phase train "${args[@]}" "${resume[@]}"
  validate train "$stop"
  resume=(--resume "$out/train/step-0000$stop")
done
echo complete | tee "$out/status"
