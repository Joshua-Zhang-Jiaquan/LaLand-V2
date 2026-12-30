# Can the 1B pair fit on a second volume?

**Both local storage trials passed.** The project volume reported 8,449.58 GiB available and the original research volume 747.33 GiB. The existing 23-screen accounting leaves room for the earlier work, subject to other use. Putting all future checkpoints in the original location would exceed its available capacity. The separate location still needs a worker-side check and independent approval.

[First observation](local-a.json) · [Repeat](local-b.json) · [Recalculate](balance.py) · [Transfer operation](../transfer_ops/README.md#optional-separate-volume-for-a-new-production-pair)

## Additional checkpoint storage

All values are GiB. Use the lesser of the two free-space readings on each volume. Reserve the full remaining S33 storage while its scheduler record is outstanding. Both scenarios include four finalists. The [earlier inventory](../retention_review/README.md) supplies the 32 model shapes and all 207 possible pairs. The illustrative row includes extra checks, exits and retained runs at the previous planning frequencies.

| Scenario | All future tensor payloads | Single-volume shortfall | Private with temporary files | Private margin | Pair with temporary files | Project margin |
|---|---:|---:|---:|---:|---:|---:|
| Fixed | 968.13 | 220.80 | 481.10 | 266.23 | 521.10 | 7,928.48 |
| Illustrative | 1,188.38 | 441.05 | 610.73 | 136.60 | 611.72 | 7,837.86 |

The first two columns exclude transient storage. The last four separate the protected 200M campaign from the 1B pair. On the private volume, allow up to four 200M writes at once or one synthetic 1B calibration snapshot plus its 32 MiB serialization allowance, whichever is larger. The [calibration worker](../transfer_qualify/scratch.py) keeps a single active scratch file and drops it at exit. The corresponding extra allowance is 11.36 GiB. For the proposed production volume, allow one in-progress file per 1B arm beyond the retained tensors, up to 22.66 GiB in total.

The transfer alone schedules 112 writes per arm. For the largest pairing that represents 2.48 TiB of tensor writes across 224 saves, before recovery, pauses, additional comparisons, file headers, logs or reads. The 256 KiB check does not measure checkpoint throughput or bound storage growth. An allocation has to cover other work on those volumes as well. No quota has been reserved.

## Scope and boundaries

On December 29 the [probe](probe.py) ran twice from one CPU host. It opened two existing disjoint directories owned by the current user and observed free capacity. Only the candidate received a temporary directory. Each trial wrote synthetic bytes, flushed the file, replaced an empty file in the same directory and flushed that directory. Two separate interpreter processes checked the mapping and checksum. A lock blocked the first reader's lock attempt. The second acquired the lock after release. Both trials removed their synthetic entries. No private output, existing checkpoint, training data or permanent marker was moved or written.

A local device number distinguishes these mounts on this host only. These checks cannot establish common visibility, locks across machines, persistence through failure or permissions in a training allocation. Before using the [new option](../transfer_ops/store.py), verify those properties and read back a complete synthetic checkpoint from the actual worker under the approved release. The normal review, confirmation, calendar, H100-hour and hardware requirements still apply.

## Reproduce

From the repository root, the first command reads published records. The unit tests use temporary local folders. The last command is a separate live measurement. It needs existing private and candidate paths, creates only its own transient test directory and prints anonymous JSON.

```sh
export PYTHONPATH="$PWD/experiments/icml2027"
python -S -m transfer_storage.balance
python -S -m unittest -q transfer_storage.tests.test_probe transfer_storage.tests.test_balance
python -B -S -m transfer_storage.probe --private "$PRIVATE" --candidate "$CANDIDATE"
```

## December 30 capacity update

At 04:39 UTC two further [local](december30-a.json) [trials](december30-b.json) passed on the same host. Free space was 708.09 GiB on the research volume and 7,638.01 GiB on the project volume. The decreases since the December 29 pair were 39.23 GiB and 811.57 GiB. The probes cannot attribute these changes to any project. The two readings were six seconds apart. Neither provides a guarantee of future availability.

| Same four-finalist scenario | Research margin through confirmation | Project margin after transfer pair | Research shortfall if all future tensors stay there |
|---|---:|---:|---:|
| Fixed | 226.99 GiB | 7,116.91 GiB | 260.04 GiB |
| Illustrative | 97.36 GiB | 7,026.28 GiB | 480.28 GiB |

Both split-volume margins include the transient allowances described above. Single-volume shortfalls exclude them. The [calculation](december30.py) holds the roster fixed at 23 receipts and continues to reserve storage for S33. Keep the separate project location in the transfer plan. Verify capacity and access again inside the allocated worker before writing any training state. The probes left the checkpoints untouched.

```sh
export PYTHONPATH="$PWD/experiments/icml2027"
python -B -S -m transfer_storage.december30 | cmp - results/icml2027/qualification/storage-dec30.json
python -B -S -m unittest discover -s "$PYTHONPATH/transfer_storage/tests" -q
```

## December 30 before the four continuations

At 07:25 UTC two [observations](preflight-34-a.json) [eight seconds apart](preflight-34-b.json) found **604.20 GiB free on the research volume and 7,233.12 GiB on the project volume**. Both local file, mapping and locking trials passed. The [updated calculation](continuation.py) verifies the 28 public component receipts at the 34-screen cutoff and drops earlier allowances for eleven more completed runs. It reserves full capacity for S20 and S36–38. Later rows can be added to the paired report without changing the cutoff.

| Four-finalist scenario | Remaining screens | Continuations | Research margin after continuations | Research margin through 200M confirmation | Project margin after 1B pair | Shortfall for all tensors on research volume alone |
|---|---:|---:|---:|---:|---:|---:|
| Fixed | 17.85 | 107.38 | 467.61 | 172.23 | 6,712.02 | 314.80 |
| Illustrative | 35.71 | 116.33 | 440.81 | 91.72 | 6,621.40 | 485.93 |

All figures are GiB. Margins include the temporary write allowance above. The single-volume shortfall counts tensors only. The illustrative case includes four saves per pending screen, 13 new saves per continuation and 26 retained payloads per 10B run. One additional publication beyond this allowance costs about 2.24 GiB at 200M or 11.33 GiB at 1B. Measure again before each stage. Occupancy from other jobs, user quotas, extra recovery points and serialization overhead can reduce these margins. No quota was reserved, no worker mount was tested and no training state was moved. The [full calculation](../../../results/icml2027/qualification/storage-34.json) includes the two original timestamps and byte counts.

```sh
export PYTHONPATH="$PWD/experiments/icml2027"
python -B -S -m transfer_storage.continuation | cmp - results/icml2027/qualification/storage-34.json
python -B -S -m unittest discover -s "$PYTHONPATH/transfer_storage/tests" -q
```
