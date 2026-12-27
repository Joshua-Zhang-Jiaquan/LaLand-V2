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
evidence=${5:?milestone directory}
arm=${6:?variant}
prior=${7:?checkpoint}
pin=${8:?manifest digest}
case "$arm" in
    iterative) history=--history;;
    low) history=--no-history;;
    *) exit 2;;
esac
common=(--size pilot --variant "$arm" "$history" --seed 42 --context 4096 --stride 8 --rounds 2
    --data "$scratch/store" --save-every 250 --steps 3815 --horizon 3815 --micro 8 --ce-chunk 4096
    --defer-sync --scan-group 16 --scan-tile 32 --activation-gib 32 --min-power 7 --ce-live-gib 54
    --foundation "$out/foundation/step-00000954")
python "$here/extend.py" "$out" "$prior" "$pin" "$evidence" "${common[@]}"
cp -r "$pilot/store" "$scratch/store"
cp -r "$raw" "$scratch/raw"
phase() {
    local name=$1
    shift
    mark "$arm $name"
    bash scripts/hl.sh "$name" "${common[@]}" "$@" >"$out/$name.log" 2>&1
}
# Keep temporary release snapshots local where capacity allows. Keep accounting evidence.
proofroot=$scratch
available=$(df -PB1 "$scratch" | awk 'NR==2{print $4}')
if ((available < 240*1024*1024*1024)); then
    echo "Insufficient temporary qualification storage" >&2
    exit 1
fi
phase probe --out "$proofroot/probe"
phase profile --out "$proofroot/profile" --probe "$proofroot/probe"
if [[ "$proofroot" == "$scratch" ]]; then
    for kind in probe profile; do
        mkdir -p "$out/$kind"
        cp "$proofroot/$kind"/{run.json,receipt.json,train.jsonl,checkpoints.json} "$out/$kind/"
    done
fi
test -f "$evidence/b03-reserve/reserved"
cp -r "$out/$arm" "$scratch/$arm"
proof=(--out "$scratch/$arm" --probe "$proofroot/probe" --profile "$proofroot/profile" --resume "$scratch/$arm/$(basename "$prior")")
phase check "${proof[@]}"
phase train "${proof[@]}"
mark "persist low"
python "$here/persist.py" persist "$scratch/$arm" "$evidence/b03-reserve" "$out/$arm"
mark "evaluate $arm"
mkdir "$out/scores"
torchrun --standalone --nnodes=1 --nproc-per-node=8 "$here/score.py" "$out/$arm/step-00003815" "$scratch/store" "$out/scores" >"$out/score.log" 2>&1
python - "$out/$arm/step-00003815" <<'PY'
from laland.hl_checkpoint import verify
from pathlib import Path
import sys
m=verify(Path(sys.argv[1]),training=True)
assert m['step']==3815
print('verified', m['step'], m['validation'])
PY
mark complete
