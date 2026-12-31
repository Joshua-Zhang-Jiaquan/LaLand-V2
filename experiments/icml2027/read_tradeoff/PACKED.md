# What changes in packed development text?

At step 8,954 the shorter neural read wins on this reused panel. Mean
loss is **4.75666** with one 16K neural read and **4.77533** with two
65K reads. Both have a 65K lexical index. The difference of −0.01867
nats per target has a paired 95% interval of [−0.02818, −0.01017].

[Prospective transfer protocol](DEVELOPMENT.md) · [All scores and intervals](packed-8954.json) · [Continuous training comparison](README.md)

The intervention holds F2 weights and target slots fixed. Twenty reciprocal
pairs supply 40 continuations and 10,240 targets. Ten pairs are English and
ten are Chinese. Each draw resamples intact pairs within language and
averages the two languages equally. Intervals use 10,000 draws at seed 42.
The source panel has been used before. The comparisons describe a fixed
checkpoint and these histories.

| Neural window and reads | No lexical index | 16K index | 65K index |
|---|---:|---:|---:|
| 16K, one | 4.91790 | 4.75943 | 4.75666 |
| 16K, two | 4.91813 | 4.75968 | 4.75693 |
| 65K, one | 4.93882 | 4.77766 | 4.77498 |
| 65K, two | 4.93913 | 4.77802 | 4.77533 |

## Where the difference comes from

At a fixed 65K index, shortening a single neural read from 65K to 16K
accounts for −0.01832 [−0.02791, −0.00988]. Removing the second read
at 65K accounts for −0.00035 [−0.00071, +0.00002]. Reversing the
order gives −0.01840 and −0.00028, respectively, before rounding.
Most of the difference here comes from limiting neural history. The
increment from the second query remains unresolved. These are inference
changes. F1 and F2 trained separately can show a different ordering.

| Targets | English difference | Chinese difference | Mean and 95% interval |
|---|---:|---:|---:|
| All | −0.01721 | −0.02014 | −0.01867 [−0.02818, −0.01017] |
| Block starts | +0.00045 | −0.00723 | −0.00339 [−0.02514, +0.01736] |
| Later in block | −0.01778 | −0.02055 | −0.01916 [−0.02911, −0.01019] |

Extending only the lexical index for the single 16K read lowered loss by
0.00277 [−0.00291, +0.01137]. The extra lexical history also has an
uncertain effect on this panel. The corresponding comparison on the
continuous training histories is different. Source selection, packing and
language coverage all change between the panels. A paired intervention on
the same records is needed to isolate the effect of packing.

Use the reduced configuration as a **candidate** for matched timing,
with the complete index charged during prefill and decoding. Its observed
advantage here cannot establish end-to-end speed, generalization to intact
documents or permission to drop a query in training.

## Reproduction

All 20,480 legacy reference terms matched exactly. The native reference
and the independent audit of 81,920 posterior scores each differed by at
most 1.78 × 10⁻¹⁵ nats. The run checked 20,480 visible-prefix lookups.
The result and both replays matched byte for byte. Pair-level score arrays
and document identifiers remain private.

From `experiments/icml2027` with the authorized private development
archive and CPU dependencies, use a fresh output directory for the first
command. For replay, supply the receipt printed by that run.

```sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m historical_reader read_tradeoff.packed \
  --root "$CYCLE_FOUR" --pilot "$PILOT" --archive "$ARCHIVE" \
  --private "$PAIRS" | cmp - read_tradeoff/packed-8954.json
python -B -m historical_reader read_tradeoff.packed \
  --root "$CYCLE_FOUR" --pilot "$PILOT" --archive "$ARCHIVE" \
  --private "$PAIRS" --receipt "$RECEIPT" --replay | cmp - read_tradeoff/packed-8954.json
```
