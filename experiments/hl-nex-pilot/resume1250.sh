#!/usr/bin/env bash
# One allocation. Requalify on its actual hardware, then restore all DDP ranks.
set -euo pipefail
common=(--size pilot --variant iterative --seed 42 --context 4096 --stride 8 --rounds 2 --data "$scratch/store" --save-every 250 --steps 3815 --horizon 3815 --history --micro 16 --ce-chunk 4096 --defer-sync --scan-group 16 --scan-tile 32)
configure_recovery(){
    case "$1" in
      I) args=("${common[@]}" --activation-gib 40 --min-power 7 --ce-live-gib 54);;
      H) args=("${common[@]}" --activation-gib 38 --min-power 8 --ce-live-gib 0);;
      *) return 2;;
    esac
}
prepare_recovery(){
    configure_recovery "$candidate"
    mkdir "$R/$candidate"
    python -u "$O/import1250.py" "$R" "$candidate" "$prior" "${args[@]}"
    prefix="$R/$candidate"
    restored="$prefix/iterative/$(basename "$prior")"
    args+=(--foundation "$R/foundation/step-00000954")
}
launch_phase(){
    local phase=$1
    shift
    [[ ! -e "$O/hold" ]] || return 1
    mark "iterative $candidate $phase"
    local log="$prefix/$phase.log"
    if ! bash scripts/hl.sh "$phase" "${args[@]}" "$@" >"$log" 2>&1; then
        tail -35 "$log"
        if grep -qiE 'OutOfMemoryError|CUDA out of memory|unsafe pilot board memory estimate' "$log"; then
            return 42
        fi
        return 1
    fi
}
qualify_and_continue(){
    launch_phase probe --out "$prefix/probe" || return $?
    launch_phase profile --out "$prefix/profile" --probe "$prefix/probe" || return $?
    local proof=(--out "$prefix/iterative" --probe "$prefix/probe" --profile "$prefix/profile" --resume "$restored")
    launch_phase check "${proof[@]}" || return $?
    launch_phase train "${proof[@]}" || return $?
    test -f "$prefix/iterative/step-00003815/complete.json" || return 1
}
resume_stages(){
    candidate=I
    prior="$O/a05/iterative/step-00001250"
    prepare_recovery
    if qualify_and_continue; then return 0; else rc=$?; fi
    [[ $rc == 42 ]] || return "$rc"
    # Only a confirmed memory failure triggers the lower-memory fallback.
    mark "I memory limit; recovering with H"
    prior=$(python - "$prefix/iterative" <<'PY'
from pathlib import Path
import sys,json
d=Path(sys.argv[1])
latest=json.loads((d/'checkpoints.json').read_text())['latest'][-1]
p=d/latest
assert p.parent==d and (p/'complete.json').is_file()
print(p)
PY
)
    candidate=H
    export MASTER_PORT=29865
    prepare_recovery
    qualify_and_continue
}
