# Generated D2 inputs at 16K and 65K

`early_step.rows.Generated(step, tiny=False)` describes one synthetic global update.
Only the two inclusive windows below are defined. Each starts with 20 warmup
updates and has 100 further updates. The tiny controls keep the step numbers
and the same number of rows per rank.

| Steps | Layout | Ranks | Global rows × width | Linked rows | Plain targets | Answer targets |
|---|---|---|---|---|---|---|
| 1–120 | Packed | 8 | 32 × 16,384 | 8 | 393,216 | 512 |
| 8,835–8,954 | Streamed | 8 | 16 × 65,536 | 4 | 786,432 | 256 |
| 1–120 | Tiny packed | 2 | 8 × 128 | 2 | 768 | 32 |
| 8,835–8,954 | Tiny streamed | 2 | 4 × 128 | 1 | 384 | 16 |

`begin` is zero for this update. `width`, `batch` and `packed` give its geometry.
`rows` returns fresh global metadata with half-open answer ranges. `get(i)`
returns fresh writable NumPy arrays of int64 IDs and Boolean answer flags.
Plain rows have all flags clear. The autoregressive objective scores every
position in plain rows and only the marked positions in linked rows.
These counts follow `training.objective.Batch` and `architecture.decoder.corruption`.

## Construction and rank exposure

For global row index `i`, seed NumPy PCG64 with `SeedSequence([42, step, i])`.
Draw the entire row as uniform integers from [16, 248070), or [16, 96) for tiny.
For a linked row copy an eight-token cue and its following answer from index
`width // 8` to the end of the row. Mark only the last 64 tokens, or 16 in tiny.
The single contiguous answer tests a fixed workload. Natural answers may have
different lengths, positions and retrieval difficulty.

Let `t` be the zero-based step within the window. Quartet `q` has one linked
row at global index `4*q + ((t + q) % 4)`. Every global row is linked on
30 updates, five in warmup and 25 afterward. The following assignments match
`training.objective.placements` with the D2 packing policy enabled.

* Packed rank `r` uses three plain rows at offsets `r + k * world_size` for
  `k` equal to 0, 1 and 2, then linked row `r` in sorted linked order. Each rank processes one
  batch of four. Its last slot is linked on all 120 updates.
* Streamed rank `r` takes row `r` and then row `r + world_size` in two serial
  forwards. The first accumulates gradients without synchronization. The
  second synchronizes. Across eight ranks two links land in each slot on
  four distinct ranks per update. At step 8,835 the linked rows are 0, 5,
  10 and 15. With two ranks the single link cycles through global rows
  0, 1, 2 and 3. At both scales each rank sees 30 links in each slot,
  five in warmup and 25 afterward.

## Byte checks

Call `digest()` outside the timed update. It visits the entire batch in global
order. The SHA-256 input begins with compact sorted-key ASCII JSON and one
line feed. The fields are `version` set to `early-step-v1`, `seed`, `step`,
`tiny`, `packed`, `width` and `rows`. Each row contributes signed little-endian
int64 IDs followed by one unsigned byte per flag, zero or one.

From `experiments/icml2027` run

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -B -m unittest discover -s early_step/tests -p test_rows.py -v
```

The tests check quota and slot exposure at every step using explicit linked
rosters and an independent placement calculation. They rebuild the first two
and final batches of every layout against twelve fixed digests. These inputs
are separate from the 131K diagnostic. This module performs no training,
timing, admission or dispatch.
