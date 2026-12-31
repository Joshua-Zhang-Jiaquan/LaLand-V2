#!/usr/bin/env bash
# One foreground student worker. The scheduler owns the timeout.
set -euo pipefail
umask 077
test "$#" -eq 4
work=$1
private=$2
pilot=$3
manifest=$4
cd -P "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NCCL_DEBUG=WARN
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset MASTER_ADDR MASTER_PORT RANK WORLD_SIZE LOCAL_RANK PET_NNODES PET_NODE_RANK PET_NPROC_PER_NODE PET_MASTER_PORT PET_MASTER_ADDR
test "$(sha256sum "$work/manifest.json" | cut -d' ' -f1)" = "$manifest"
test "$(sha256sum files.sha256 | cut -d' ' -f1)" = "$(python -I -BS -c 'import json,sys; print(json.load(open(sys.argv[1]))["release"])' "$work/manifest.json")"
grep -E '^[0-9a-f]{64}  experiments/icml2027/state_mount/verify\.py$' files.sha256 | sha256sum --check --quiet
python -I -BS experiments/icml2027/state_mount/verify.py "$work" "$private" "$pilot" "$manifest"
test ! -L "$work/../worker.lock"
exec 9>>"$work/../worker.lock"
flock -n 9
test ! -e "$work/exit"
test ! -L "$work/exit"
monitor=''
finish_worker() {
  local result=$?
  if [[ -n "$monitor" ]]; then kill "$monitor" 2>/dev/null || true; fi
  printf '%d %d\n' "$result" "$(date +%s)" >"$work/exit.part"
  mv "$work/exit.part" "$work/exit"
}
trap finish_worker EXIT
test ! -e "$private/pause"
test ! -L "$private/pause"
test -f "$pilot/../hl-next16/hold"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw --format=csv,noheader,nounits -l 2 >>"$work/gpu.csv" 2>>"$work/monitor.log" 9>&- &
monitor=$!
python -m state_loop.worker "$work" "$private" "$pilot" "$manifest" 2>&1 | tee -a "$work/worker.log"
