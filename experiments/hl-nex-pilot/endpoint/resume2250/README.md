# L-only restart after step 2,250

The L-only arm finished step 2,499 but failed to persist step 2,500 on shared storage. A quota error was independently observed on the same filesystem. The eight partial rank files were unusable. All ten payloads in the last complete checkpoint at step 2,250 passed their original SHA-256 checks.

The retry keeps the 8 × 2 layout and existing 3,815 horizon. [extend.py](extend.py) checks the pinned L-only checkpoint and unchanged optimizer ownership. The earlier layout comparison had already passed on this arm, so the retry reuses its layout and reruns the actual hardware qualification. The new launcher keeps temporary qualification states on node-local storage and checks free space first.

The following setup recreates the launcher directory from this checkout. The three common helpers are byte-identical to those in the [parent directory](../README.md). Run from this directory with the same private evidence and offline wheels as the original endpoint.

```bash
work=$(mktemp -d)
cp ../{compare,decision,score}.py ./{extend,compare3815,test_retry}.py ./finish.sh "$work/"
python -m pytest -q "$work/test_retry.py"
bash "$work/finish.sh" "$LOW_RETRY" "$PILOT_ROOT" "$RAW" "$WHEELS" "$MILESTONE" low \
  "$MILESTONE/b01/low/step-00002250" "$LOW_PIN"
python "$work/compare3815.py" "$PILOT_ROOT" "$EARLIER_CONTROL" "$MILESTONE" "$HL_OUT" "$LOW_RETRY"
```

The [comparison](compare3815.py) validates the imported parent digest, checkpoint payload identities, unchanged training settings and actual restart marker before combining the intervals. Steps 2,001–2,250 come from the original L-only log. Steps 2,251–3,815 come from the retry. The matched cost excludes the failed tail and launch overhead. The original log remains available privately for total resource accounting.
