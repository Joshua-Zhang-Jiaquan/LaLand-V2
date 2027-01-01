# Generated D2 update inputs

`generated_step.rows.Generated(step, *, tiny=False)` supplies one synthetic global update. Steps 10,883 through 11,002 are inclusive. Use `begin=0` with the [unpacked objective](../training/objective.py). Each `get(index)` returns fresh, writable one-dimensional NumPy arrays of int64 IDs and bool answer flags. `rows` returns a fresh metadata list. The masks mark answers only. Plain rows use the ordinary training objective.

| Geometry | Full | Tiny |
|---|---:|---:|
| Positions per row | 131,072 | 256 |
| Ranks × serial rows | 8 × 2 | 2 × 2 |
| Plain / linked rows | 12 / 4 | 3 / 1 |
| Total marked positions | 256 | 16 |
| ID range, upper bound excluded | [16, 248070) | [16, 96) |
| Early cue start, zero-based | 16,384 | 32 |
| Single answer range | [131008, 131072) | [240, 256) |

## Construction

For each zero-based global row within an update, initialize NumPy PCG64 from `SeedSequence([42, step, index])`. Draw the entire int64 row uniformly before copying. Each linked row repeats the eight-ID cue and the following answer from the early location at the end. The final mask excludes the cue. Neither row type encodes a semantic question.

Let `t = step - 10883`. For full inputs, the four linked ranks are `(t + 2*j) % 8` for `j = 0, 1, 2, 3`. The first two ranks carry a link in their first serial slot and the remaining two in their second. A slot maps to `rank + 8*slot`. The first update therefore links rows 0, 2, 12 and 14. Tiny links row `t % 4` with rank `t % 2`. In either layout all ranks alternate membership each update and receive exactly 30 links in each slot over the 120 steps.

## Replay

`digest()` returns lowercase SHA256 hex. The header is compact, sorted-key ASCII JSON followed by one LF. It contains `version="generated-step-v1"`, `seed=42`, `step`, `tiny`, `width` and the ordered `rows` list with task and half-open answer ranges. Append each global row in order, first little-endian signed int64 IDs and then an unpacked byte per mask entry. Hashing materializes all rows in sequence. Keep it outside timed updates. The [tests](tests/test_rows.py) pin both endpoint digests for each size using NumPy 1.26.4.

Run from `experiments/icml2027` with NumPy installed.

~~~sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s generated_step/tests -p test_rows.py -v
~~~

The full answer is one contiguous range spanning two 32-position blocks. The tiny range occupies half a block. Use the generated accessor directly. The file-backed training bundle enforces different annotation limits. The shapes support a compute safety check only. Random continuations and controlled rank placements cannot establish retrieval quality, realistic load balance or training eligibility.
