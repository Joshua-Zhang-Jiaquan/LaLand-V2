# Skip outer replay for streamed state students

This opt-in training prototype composes [stream_state](../stream_state) mode `both` with the [outer group bypass](../stream_outer). P1, P2, D1 and D2 keep the original [state reader](../state_loop/model.py), teacher basis, seeds, decoder, objective and parameter names. A private binding of [the forward](../architecture/network.py) calls each group directly. Each segment still receives its detached teacher slice as a checkpoint input. The group body still sums FP32 segment statistics in order and the row still sums those group totals in order. Changing the group size can change rounding.

Use `from state_speed import make, row_scope`. Construct `make("D2", "200m")` for the candidate or pass `bypass=False` for its nested checkpoint control. Load the same state in both. Place `with row_scope(net) as counts` inside the synchronization policy for **one row including its entire backward**. Pass the original teacher features and row seeds with uncached BF16 autocast during forward. Retain the caller's global denominator and serial row order. Close that scope before the next row or optimizer step. Each row reuses one detached BF16 table cast with separate gradient paths for the CE tiles. The segment replay retains internal activations. No trainer imports this package.

The 200m guard accepts widths 131072, 262144 and 524288 with segment 4096, group 16 and CE tile 256. At 65536 the original model already skips outer replay. Packed rows, shorter widths, evaluation and teacher-free calls are outside this prototype.

## Generated checks

From `experiments/icml2027` run the single-process checks and the work counter.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -m unittest discover -s state_speed/tests -v
python -B -m state_speed.tests.test_speed
```

Each student gets a separate one-update test with a tiny frozen FP32 teacher. Three plain rows and one 11-label linked row run serially. P1 and D1 use two groups of two 64-position segments. P2 and D2 add a 32-position tail and exercise norm clipping. The checks require byte equality with native initialization, basis, outputs, combined loss, gradients after every row, clipped gradients, updated weights and AdamW state. Other checks cover missing backward, invalid inputs, scope cleanup and group replay.

The generated D2 counter uses the linked 288-position row with 0, 4, 4, 0 and 3 labels in the five segments. It counts ATen mm and bmm at two FLOPs per multiply-accumulate plus full BF16 conversions of the active tied table. Backward includes replay.

| Path | Casts forward + backward | Forward matrix FLOPs | Backward matrix FLOPs |
|---|---:|---:|---:|
| Native | 5 + 12 | 45,051,712 | 186,737,920 |
| Cast and retention | 1 + 0 | 45,051,712 | 155,874,560 |
| Private nested control | 1 + 0 | 45,051,712 | 155,874,560 |
| Direct groups | 1 + 0 | 45,051,712 | 135,855,232 |

Direct groups reduced the counted matrix work by 10.0% versus cast and retention and 22.0% versus native on this one sparse fixture. The counter excludes fused kernels, teacher generation and AdamW. Hardware throughput and full-size parity require separate measurement.

The two-rank CPU adapter runs the existing [generated replay](../stream_state/distributed.py) for native and direct groups. It checks consecutive updates, self-restart and native-to-candidate restart against the [pinned reference](../stream_state/distributed.json). Exact comparison requires the same PyTorch build and CPU math path. Two independent CPU passes for P1, P2, D1 and D2 produced identical [records](distributed.json). For each arm both update digests and the restart checks match the registered reference. The runtime warned that its search for unused parameters added graph traversal on this example. Keep the DDP configuration fixed for comparison. We have no H100 throughput measurement for this proposal.

```sh
set -e
trial=$(mktemp -d)
for pass in first second
do
    mkdir "$trial/$pass"
    for arm in P1 P2 D1 D2
    do
        python -B -m state_speed.distributed "$arm" > "$trial/$pass/$arm.json"
    done
done
python -BS state_speed/collect.py --passes "$trial/first" "$trial/second" | cmp - state_speed/distributed.json
python -BS state_speed/collect.py | cmp - state_speed/distributed.json
```

## Memory risk

At width 524288 the [boundary estimate](../stream_outer/README.md) for BF16 K/V chunks and posting snapshots rises from 426 to 1,658 MiB. The table cast occupies 121.13 MiB and a 640-wide teacher row occupies 640 MiB in BF16 or 1,280 MiB in FP32. Peak memory also depends on activation lifetimes, logits and allocator behavior. Before adoption measure per-rank peak allocated and reserved memory at each width, check parity through distributed accumulation and restart, and time synchronized full updates including teacher execution.
