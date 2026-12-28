#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
z=$(dirname "$here")
v=$(dirname "$z")
q="$v/hl-round2"
pilot="$v/hl-cache-fe920d6"
out="$z/${1:?fresh attempt name}"
cd "$z"
sha256sum --check eval.sha256
mkdir "$out"
exec > >(tee -a "$out/launch.log") 2>&1
scratch=$(mktemp -d)
trap 'rc=$?; echo "$rc $(date -u)" >"$out/exit"; rm -rf -- "$scratch"; exit "$rc"' EXIT
export PYTHONPATH="$pilot/source:$pilot:$scratch/site"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -m pip install -q --no-index --no-deps --target "$scratch/site" "$v/runtime/wheels"/{pyahocorasick,tokenizers,pyarrow}-*.whl
python - <<'PY'
import torch
assert torch.cuda.device_count()==8
assert all("H100" in torch.cuda.get_device_name(i) for i in range(8))
PY
for arm in A C B D; do
    echo "524288 $arm" | tee "$out/status"; date -u
    torchrun --standalone --nnodes=1 --nproc-per-node=8 "$here/distance.py" "$q/panel" "$q/a01" "$out" "$arm" >"$out/$arm.log" 2>&1
done
python "$here/aggregate.py" "$out"
echo complete | tee "$out/status"
