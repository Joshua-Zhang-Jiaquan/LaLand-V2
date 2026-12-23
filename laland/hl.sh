#!/usr/bin/env bash
set -euo pipefail
umask 077
case "${1:-}" in
  inspect|pack|fixture) exec python -m laland.hl_data "$@" ;;
  audit|train|evaluate|report|export) module=$1; shift; exec python -m "laland.hl_$module" "$@" ;;
  hardware|probe|check|profile) exec python -m laland.hl_release "$@" ;;
  *) echo "Use audit, inspect, pack, fixture, hardware, probe, profile, check, train, evaluate, report or export"; exit 2;;
esac
