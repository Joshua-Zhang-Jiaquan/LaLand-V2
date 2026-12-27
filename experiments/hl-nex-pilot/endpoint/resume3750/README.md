# Last 65 steps of the paired L-only control

The two failed shared-storage writes left incomplete rank files. The first restart reused 2,250. The final restart uses the verified step 3,750. Both keep the same 8 × 2 layout and data order.

- [extend.py](extend.py) binds the restore to the complete step-3,750 manifest, the matched settings and the same 3,815-step optimizer horizon.
- [persist.py](persist.py) reserves shared space before submission. The launcher runs the final updates on node-local storage, validates the local checkpoint, writes to the existing reserved files, syncs and verifies the shared copy, then renames the directory. Only the final checkpoint and run metadata are copied back. An interrupted directory without the verified final name is unusable.
- [compare3815.py](compare3815.py) checks both restart links and pairs document identities, masks, targets and training intervals. It joins 2,001–2,250, 2,251–3,750 and 3,751–3,815 from separate attempts. The cost analysis excludes 249 and 64 logged updates from failed tails. Failed checkpoint writes and qualification remain separate from the matched quality comparison.

## Reproduce the final leg

Use the original private environment in the [endpoint method](../README.md). Run from this directory. Place the script directory where the allocation can access it. Use a fresh reservation directory on the same filesystem as the output.

```bash
mkdir "$WORK"
cp ../{compare,decision,score}.py ./*.py ./finish.sh "$WORK/"
python -m pytest -q "$WORK"
parent="$MILESTONE/b02/low/step-00003750"
python "$WORK/persist.py" reserve "$parent" "$MILESTONE/b03-reserve"
bash "$WORK/finish.sh" "$LOW_FINAL" "$PILOT_ROOT" "$RAW" "$WHEELS" "$MILESTONE" low "$parent" "$LOW_PIN"
python "$WORK/compare3815.py" "$PILOT_ROOT" "$EARLIER_CONTROL" "$MILESTONE" "$HL_OUT" "$LOW_FINAL"
```

The tests cover rejected restart digests, gap detection, matched cost totals, preservation of reserved storage and withholding publication after a failed checksum.
