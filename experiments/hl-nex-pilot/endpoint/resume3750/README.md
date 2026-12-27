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

## Audit both endpoints

[Final results](../../../../results/hl-nex-milestone/FINAL.md) use the exact job directory names below. The earlier control argument is the directory containing its low subdirectory. Copy the comparison helpers as above and run from the same private environment with the frozen pilot source. The ledger is opened read-only. The audit requires the two final native checkpoints and training logs from all legs.

```bash
python "$WORK/compare3815.py" "$PILOT_ROOT" "$EARLIER_CONTROL" "$MILESTONE" \
    "$MILESTONE/h02" "$MILESTONE/b03" > paired3815.json
OMP_NUM_THREADS=4 python "$WORK/audit.py" "$PILOT_ROOT" "$EARLIER_CONTROL" \
    "$MILESTONE" paired3815.json > audit3815.json
```

[audit.py](audit.py) expects H/L logs in r01 and h02 and L-only logs in l01, b01, b02 and b03. It checks both final manifests, ten files each, rank identity, cursor, position and scheduler state, RNG tensor metadata and the eight complete DDP optimizer replicas per arm. It checks AdamW groups, moment shapes, ages and finite values. This CPU audit does not replay CUDA RNGs. It also checks the ledger and duplicated updates, reconstructs training costs and selects the lowest observed H/L CE under the L-only budget. The budget tests include an overrun that would win under nearest-neighbor matching.

The [chart](plot_budget.py) can be regenerated from the repository root with Python and Matplotlib 3.9.2. It uses just the published aggregate comparison.

```bash
python experiments/hl-nex-pilot/endpoint/resume3750/plot_budget.py results/hl-nex-milestone
```
