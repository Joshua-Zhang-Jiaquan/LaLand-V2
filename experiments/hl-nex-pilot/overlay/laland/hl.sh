#!/usr/bin/env bash
set -euo pipefail
umask 077
action=${1:-}
case "$action" in
  inspect|pack|fixture) exec python -m laland.hl_data "$@" ;;
  audit|evaluate|report|export|reference) shift; exec python -m "laland.hl_$action" "$@" ;;
  screen) shift; module=laland.hl_screen ;;
  train) shift; module=laland.hl_train ;;
  hardware|probe|check|profile) module=laland.hl_release ;;
  *) echo "Use audit, inspect, pack, fixture, hardware, probe, profile, check, train, evaluate, report, reference or export"; exit 2;;
esac
for arg in "$@"; do
  case "$arg" in --help|--dry-run|-h) exec python -m "$module" "$@";; esac
done
gpus=${GPUS:-1}
nodes=${NNODES:-1}
node=${NODE_RANK:-0}
[[ "$nodes" =~ ^[1-9][0-9]*$ && "$gpus" =~ ^[1-9][0-9]*$ && "$node" =~ ^[0-9]+$ ]] && ((node<nodes && nodes*gpus<=16)) || {
  echo "Check GPU count, node count and node rank"; exit 2
}
if ((gpus*nodes==1)); then exec python -m "$module" "$@"; fi
addr=127.0.0.1
if ((nodes>1)); then addr=${MASTER_ADDR:?set MASTER_ADDR}; fi
exec torchrun --nnodes="$nodes" --node-rank="$node" --nproc-per-node="$gpus" \
  --master-addr="$addr" --master-port="${MASTER_PORT:-29500}" -m "$module" "$@"
