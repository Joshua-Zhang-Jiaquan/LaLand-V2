#!/usr/bin/env bash
# Single foreground process. An exit receipt never authorizes another command.
set -euo pipefail
umask 077
work=$1
private=$2
pilot=$3
manifest=$4
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NCCL_DEBUG=WARN
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset MASTER_ADDR MASTER_PORT RANK WORLD_SIZE LOCAL_RANK PET_NNODES PET_NODE_RANK PET_NPROC_PER_NODE PET_MASTER_PORT PET_MASTER_ADDR
test ! -L "$work/../worker.lock"
exec 9>"$work/../worker.lock"
flock -n 9
test ! -e "$work/exit"
monitor=''
finish_attempt() {
  local code=$?
  if [[ -n "$monitor" ]]; then kill "$monitor" 2>/dev/null || true; fi
  printf '%d %d\n' "$code" "$(date +%s)" >"$work/exit.part"
  mv "$work/exit.part" "$work/exit"
}
trap finish_attempt EXIT
test ! -e "$private/pause"
test -f "$pilot/../hl-next16/hold"
test "$(sha256sum "$work/manifest.json" | cut -d' ' -f1)" = "$manifest"
test "$(sha256sum files.sha256 | cut -d' ' -f1)" = "$(python -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["release"])' "$work/manifest.json")"
python -I -S -B - <<'END'
from pathlib import Path
allowed = {row.split("  ", 1)[1] for row in Path("files.sha256").read_text().splitlines()}
allowed.add("files.sha256")
for item in Path(".").rglob("*"):
    if item.is_symlink() or not (item.is_dir() or (item.is_file() and str(item) in allowed)):
        raise SystemExit("Unregistered files in release")
END
sha256sum --check --quiet files.sha256
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw --format=csv,noheader,nounits -l 2 >>"$work/gpu.csv" 2>>"$work/monitor.log" 9>&- &
monitor=$!
python -m transfer_ops.worker "$work" "$private" "$pilot" "$manifest" 2>&1 | tee -a "$work/worker.log"
