#!/usr/bin/env bash
# Run a single explicit phase. No training starts by default.
set -euo pipefail
umask 077
if [[ $# -ne 1 ]]; then
  echo "Usage: bash scripts/30b.sh {hardware|prepare|pack|probe|check|train}" >&2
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

proof=(--probe "$probe")
if [[ -n "${PACKING_REPORT:-}" ]]; then
  proof+=(--packing-report "$PACKING_REPORT")
fi

workers() {
  [[ "$size" == 1b || "$size" == pilot ]] || { echo "Use SIZE=1b or SIZE=pilot"; exit 2; }
  [[ "$nodes" =~ ^[1-9][0-9]*$ && "$gpus" =~ ^[1-9][0-9]*$ && "$rank" =~ ^[0-9]+$ ]] && (( rank < nodes )) || {
    echo "Check NNODES, NODE_RANK and GPUS" >&2
    exit 2
  }
}
launch() {
  local module=$1
  shift
  local runner=(python)
  local addr=127.0.0.1
  if (( nodes > 1 )); then
    addr=${MASTER_ADDR:?set MASTER_ADDR}
  fi
  if (( nodes * gpus > 1 )); then
    runner=(torchrun --nnodes="$nodes" --node-rank="$rank" --master-addr="$addr" --master-port="${MASTER_PORT:-29500}" --nproc-per-node="$gpus")
  fi
  "${runner[@]}" -m "$module" \
    --data "$data" --size "$size" --variant "$variant" --cap "$cap" "$@"
}
case "$1" in
  hardware)
    workers
    launch laland.release --hardware-only
    ;;
  prepare)
    args=(--out "$data" --exclude "${EXCLUSIONS:?set EXCLUSIONS to a local benchmark stem file}" --reserve "${RESERVE:-0.1}")
    if [[ -n "${LOCAL_N3:-}" ]]; then args+=(--local "$LOCAL_N3"); fi
    python -m laland.prepare "${args[@]}"
    ;;
  pack)
    python -m laland.audit --data "$data" --pack-all --cap "$cap" --out "$report"
    ;;
  probe)
    workers
    launch laland.train --device cuda --profile --out "$probe" --until 1
    launch laland.train --device cuda --profile --out "$probe" --resume "$probe/step-00001.pt" --until 4
    ;;
  check)
    workers
    launch laland.release "${proof[@]}"
    ;;
  train)
    workers
    args=(--device cuda --out "$out" --until "${UNTIL:-45000}" --keep "${KEEP:-2}")
    if [[ -n "${RESUME:-}" ]]; then args+=(--resume "$RESUME"); fi
    launch laland.train "${proof[@]}" "${args[@]}"
    ;;
  *)
    echo "Unknown phase $1" >&2
    exit 2
    ;;
esac
