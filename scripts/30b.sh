#!/usr/bin/env bash
# Run a single explicit phase. No training starts by default.
set -euo pipefail
umask 077
if [[ $# -ne 1 ]]; then
  echo "Usage: bash scripts/30b.sh {prepare|pack|probe|check|train}" >&2
  exit 2
fi

data=${DATA:-runs/n3}
out=${OUT:-runs/full}
probe=${PROBE:-runs/probe}
cap=${CAP:-1048576}
size=${SIZE:-1b}
variant=${VARIANT:-full}
nodes=${NNODES:-1}
gpus=${GPUS:-1}
rank=${NODE_RANK:-0}
report=${PACKING_REPORT:-"$data/packing-$cap.json"}

workers() {
  [[ "$nodes" =~ ^[1-9][0-9]*$ && "$gpus" =~ ^[1-9][0-9]*$ && "$rank" =~ ^[0-9]+$ ]] && (( rank < nodes )) || {
    echo "Check NNODES, NODE_RANK and GPUS" >&2
    exit 2
  }
}
launch() {
  local args=(--standalone)
  if (( nodes > 1 )); then
    args=(--nnodes="$nodes" --node-rank="$rank" --master-addr="${MASTER_ADDR:?set MASTER_ADDR}" --master-port="${MASTER_PORT:-29500}")
  fi
  torchrun "${args[@]}" --nproc-per-node="$gpus" -m laland.train --device cuda \
    --data "$data" --size "$size" --variant "$variant" --cap "$cap" "$@"
}
check_release() {
  python -m laland.release --data "$data" --packing-report "$report" --cap "$cap" \
    --workers "$((nodes*gpus))" --size "$size" --variant "$variant" --probe "$probe"
}

case "$1" in
  prepare)
    args=()
    if [[ -n "${LOCAL_N3:-}" ]]; then args=(--local "$LOCAL_N3"); fi
    python -m laland.prepare --out "$data" --exclude "${EXCLUSIONS:?set EXCLUSIONS to a local benchmark stem file}" \
      --reserve "${RESERVE:-0.1}" "${args[@]}"
    ;;
  pack)
    python -m laland.audit --data "$data" --pack-all --cap "$cap" --out "$report"
    ;;
  probe)
    workers
    launch --profile --out "$probe" --until 1
    launch --profile --out "$probe" --resume "$probe/step-00001.pt" --until 4
    ;;
  check)
    workers
    check_release
    ;;
  train)
    workers
    check_release
    args=()
    if [[ -n "${RESUME:-}" ]]; then args=(--resume "$RESUME"); fi
    launch --out "$out" --packing-report "$report" --until "${UNTIL:-45000}" \
      --keep "${KEEP:-2}" "${args[@]}"
    ;;
  *)
    echo "Unknown phase $1" >&2
    exit 2
    ;;
esac
