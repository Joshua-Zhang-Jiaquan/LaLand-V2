# Skip the vocabulary weight derivative for empty CE tiles

This tiny CPU experiment changes one edge of [state_direct](../state_direct). The original [segment](../architecture/network.py) selects features and targets and splits them into tiles. The [adapter](__init__.py) checks that their row counts agree. Every nonempty target vector goes through the original head, including a single target with ID zero. Only a pair of zero-length inputs uses the detached BF16 table directly. The vocabulary gradient from an empty product would be identically zero.

Both linear calls, the feature derivative, the tied embedding path, the copy head and the teacher loss remain active. Row order, segment replay, FP32 group sums and nonempty derivatives are unchanged. A row with no CE targets still has one table cast. Use `net = state_empty.make("D2")` with one complete forward and backward inside `with state_empty.row_scope(net)`. The scope checks replay and requires exactly one padded derivative per nonempty original tile.

## Generated checks

From `experiments/icml2027` run

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -m unittest discover -s state_empty/tests -v
python -B -m state_empty.probe
python -BS state_empty/bounds.py
```

The [single-process tests](tests/test_empty.py) matched P1, P2, D1 and D2 byte for byte against the direct head on outputs, serial two-row accumulation, averaged and clipped gradients, updated weights and AdamW state. Each four-row update at width 288 used 18 table derivatives instead of 20. A D2 test at width 256 used 63 of 64 with a 13-target CE tile. An all-empty D2 row and isolated fractionally weighted targets at segment boundaries also matched through backward.

The [D2 probe](probe.py) matched BF16 matrix results to the storage consumed by each padded gradient. Both paths executed five forward and five replay projections per row. The plain row retained all five derivatives. The linked row had 0, 4, 4, 0 and 3 targets, so it retained three derivatives. Across these two tiny rows the sums of BF16 derivative result sizes fell from 30,720 to 24,576 bytes and FP32 sizes from 64,000 to 51,200 bytes.

## Practical ceiling

The [arithmetic estimate](bounds.py) assumes the [training geometry](../../hl-block200/data.py) with 12 plain and four linked rows per update, 4,096 positions per segment and 256 targets per CE tile. Each plain segment always needs 16 derivatives. Each linked row has sixteen short block-aligned answers totaling at most 64 targets. They occupy between one and sixteen segments. Each occupied segment needs one derivative.

| Width | Original derivatives per global update | Possible omissions | Maximum share |
|---:|---:|---:|---:|
| 131,072 | 6,272 | 64–124 | 1.98% |
| 262,144 | 12,544 | 192–252 | 2.01% |
| 524,288 | 25,088 | 448–508 | 2.02% |

Only empty products disappear. They have zero multiply-accumulate work but still produce table-sized derivatives on this eager CPU path. The estimate covers all ranks together. It gives no measure of GPU kernel behavior, peak live memory or update speed.

The [optional two-rank replay](distributed.py) checks counts for both rank assignments and compares updates and restarts to the existing native CPU fingerprints. Use the same PyTorch build and CPU math path.

```sh
for arm in P1 P2 D1 D2
do
    python -B -m state_empty.distributed "$arm" || exit 1
done
```

We ran two independent passes of all four arms with two local Gloo ranks.
The eight reports preserved the native update fingerprints through restart.
Each candidate reloads twice. The [collector](../state_direct/collect.py)
checks the two rank notices in either order, compares all structured values
across passes and matches the [published results](distributed.json) to the
native traces. From the same directory use separate new pass directories.

```sh
export GLOO_SOCKET_IFNAME=lo
for pass in first second
do
    mkdir "$pass" || exit 1
    for arm in P1 P2 D1 D2
    do
        python -B -m state_empty.distributed "$arm" > "$pass/$arm.json" || exit 1
    done
done
python -BS state_direct/collect.py --case state_empty --passes first second | cmp - state_empty/distributed.json
```

These checks cover generated data on CPU. A real distributed GPU profile is
still required to measure runtime and peak memory.
