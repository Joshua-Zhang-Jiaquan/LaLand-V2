# More precision for the leading coordinates of an earlier key

[Question and fixed decisions](DESIGN.md) · [Cost accounting](BUDGET.md) · [Codec](codec.py) · [Paired analysis](report.py) · [Earlier attempt](../dot_code/README.md)

**M** gives each earlier event a 160-byte key and one byte of write
surprise. It keeps 480 principal coordinates from a 640-dimensional
hidden vector. The leading 160 get four bits each. The next 320 get
two. The reader projects the current query once and looks up one
partial dot product per byte, without reconstructing the earlier keys.

At 12,288 earlier events this uses 1,978,368 bytes for event storage
and 1,260,160 bytes for shared parameters. Including recent BF16 states
and all token IDs brings the count to 8,546,944 bytes. This excludes
the neural model, lexical index, transient lookup tables, scores and
other working memory. Each query still visits every earlier event.

## Decision on 64 reused histories

[All contrasts and domains](TABLES.md) · [Fit record](training.json) · [Result](result.json)

**Advance M to timing.** It passed all five checks. F2 at step 11,778
predicted the last 256 tokens of each history. The paths below share
the same 4K neural forecast and 16K lexical lookup. Loss is in nats per
target, lower is better. There are 16,384 predictions.

| Earlier keys | Key bytes per event | Loss | Correct |
|---|---:|---:|---:|
| Local only (RL) | 0 | 2.778280 | 8,106 |
| Earlier two-bit fit (C2) | 40 | 2.683571 | 8,175 |
| Smaller mixed fit (H) | 80 | 2.660944 | 8,213 |
| **Mixed precision (M)** | **160** | **2.646919** | **8,246** |
| Four bits on 320 coordinates (D4) | 160 | 2.650480 | 8,238 |
| Two bits on all coordinates (D2) | 160 | 2.663084 | 8,207 |
| Two bits without rotation of axes (Raw) | 160 | 2.666202 | 8,199 |
| Exact earlier products (Q) | 1,280 in BF16 | 2.639160 | 8,258 |

M retained **94.42%** of Q's improvement over RL, computed as
`(RL − M) / (RL − Q)`. Q still led by 0.007759
[0.003161, 0.012358] and 12 correct choices. M's excess against the
aligned archive with global opportunities (RA) was 0.009253
[0.004050, 0.014456]. Both simultaneous upper limits are below 0.020.
The simultaneous intervals cover all 14 prespecified differences.

Three findings help narrow the next experiment.

* **Allocation mattered.** At 160 key bytes, M improved over D4,
  D2 and Raw by 0.003562, 0.016165 and 0.019283, respectively.
  All three simultaneous lower limits are positive. Among these
  choices, it helped to give more precision to the leading coordinates.
* **Alignment mattered.** Rotating only M's keys raised loss by
  0.050755 [0.032095, 0.069414]. The aligned reader won on 60 of 64
  histories. The same histories informed development.
* **Quantization accounts for most of the remaining gap.** Removing it
  at 480 coordinates recovered 0.006281 [0.002607, 0.009955].
  The remaining projection gap of 0.001478 had an interval spanning
  zero. This decomposition holds on the same checkpoint and cut.

The full archive still contributes to every query. Eightfold savings
apply to key bytes alone. The comparison establishes neither lower
serving cost nor an advantage beyond 262K. The fitted projection,
one-byte write surprise, recent states and word IDs also need space.
The timings stored with the aggregate are run diagnostics from a shared
host. A balanced timing comparison is required for a speed claim.

## Verification

Training supplied 24,576 states from 192 histories. The second fit
reproduced the books. Across seven paths, the dense first-history
oracle differed by at most 1.57 × 10⁻⁷ in score. All 49 prefix checks
passed. A second evaluation reproduced all 64 histories and seven
suffix edits. Two separate aggregate reductions matched byte for byte.
An independent reduction reproduced all 14 simultaneous contrasts
within 9 × 10⁻¹⁷. The fit and result contain digests and aggregates.
The per-case arrays and trained weights remain private.

## Reproduction

From `experiments/icml2027`, using the [existing CPU environment](../dot_code/README.md),
run the generated checks and reproduce the storage table with

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m pytest -q --import-mode=importlib -p no:cacheprovider \
  rate_archive/tests dot_code/tests
python -B -m rate_archive.budget | cmp - rate_archive/BUDGET.md
```

Generated tests compare reconstructed products,
including tied cuts and partial query batches, and check accounting,
control signs, paired resampling and the 4K crop boundary. The publication
tests also check the aggregate, its source binding and the decisions.

A development replay additionally requires authorized access to the
same frozen F2 tapes, contextual reader and training prefixes as the
earlier study. No weights, data or per-history predictions are included.

1. Use `sample` on each of the 192 original training tapes in order.
   Join the samples by row. Run `codec.fit` twice, compare the leading
   directions to C1, verify the training codes and freeze the parameters.
2. Reuse the previous reader's local state, candidate counts and
   opportunity estimates. Run `close(books, name, earlier, surprise)`
   for each entry of `ARMS` before scoring. Supply the returned archive
   to `Reader` in place of the earlier C2 reader. Run the seven suffix
   edits and dense reconstruction audit before processing the rest of
   the matched panel. Require a second exact replay.
3. Join the five archived references to the seven new paths in
   `report.PATHS` order. Call `report.summarize(loss, hit, membership)`
   on path-indexed loss and hit arrays of shape (64, 256) and the same
   retrospective membership array as C2. Verify against the archived
   references and a second independent paired calculation. Call
   `report.render` to produce the tables.

The primary decision applies only to M. Compare the rendered tables
and the fitted book digests with this release. Repeating the full
bootstrap requires the private paired histories.
