# Training with two queries and predicting with one

[Exploratory protocol](DESIGN.md) · [Both corrections at fixed weights](../endpoint_correction/README.md) · [Four training paths](../reader_interaction/README.md)

[Paired results](TABLES.md) · [Flat evidence](evidence/F1.json) · [Hierarchical evidence](evidence/H1.json)

At 16K, deploying F2 with a single read retained a 0.401% reduction relative to F1 using one read (lower bound 0.224%). The upper bound on the cost of omitting the second read was 0.0019%. Both exploratory conditions passed. The contrast was similar at 4K. The result concerns the trained weights on ordinary development documents. The direct effect of adding the second read during training is unresolved, and a timing comparison is still required.

One is the native single-query checkpoint. Live uses the separate model
trained with two queries. Off keeps the weights from Live and omits the
second read. The [implementation](score.py) also maps those weights into
the native single-query model on four audit documents. It uses a distinct
read-only model view with shared parameter storage. It never writes a new
checkpoint.

The F2 decision requires a positive lower bound on loss saved at equal
reads and an upper bound below 0.10% on relative loss added by dropping the
second read. H/L is a descriptive replication at the same training seed.
The results cannot measure latency. Keep paired CPU contrasts separate from
the GPU training reports.

## The flat and hierarchical readers behaved differently

[Full contrasts](TABLES.md) · [Hierarchical records](evidence/H1.json) · [Fixed H2 weights](../endpoint_correction/README.md)

Both pairs trained on 10B positions. Here we fix the number of
inference queries at one. Compare a checkpoint trained with one query
with the first read of a checkpoint trained with two. Keep direct
copying enabled and score the same final 256 targets per document.

| Family at 16K | One query in training | Two in training, first read only | Relative loss reduction |
|---|---:|---:|---:|
| Flat | 3.690513 | 3.675709 | +0.4011% |
| Hierarchical | 3.826634 | 3.909515 | −2.1659% |

For H2 the equal-read loss disadvantage was 0.082881 nats per target,
pointwise 95% interval [0.070336, 0.096309]. All four domain means
favored H1. Using both H2 reads gave 3.909654. At fixed H2 weights,
omitting the second read changed loss by −0.000140
[−0.000304, +0.000023]. That small immediate change cannot account
for the much larger gap between the two trained checkpoints.

The hierarchical replication missed the positive-improvement condition.
The flat result gives a reason to study one-read deployment of F2.
Neither comparison isolates a training mechanism, proves a benefit from
extra context or measures serving time. The same seed and the same
256 development documents enter both families. The hierarchical pair
is a descriptive follow-up.

For the new comparison, the complete 256-document H1 archive and the
earlier H2 archive replayed twice to identical aggregate bytes.
Converting H2 into the native one-query execution reproduced the
feedback-disabled losses in all 16 conversion checks on four documents,
with and without the pointer and at both widths. An independent
calculation reproduced 228 numerical values, including the paired
loss differences, resampling intervals and relative-loss decision.

## Checking the inputs

Work from `experiments/icml2027` with the [historical environment](../historical_reader/README.md).
Use `F1` or `H1` for `ARM`, the corresponding completed 10B receipt for
`BOUNDARY`, and an empty private capture location. Use the same reviewed
round and development release paths as the two-query intervention.

```bash
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -B -m pytest --import-mode=importlib -q -p no:cacheprovider first_read/tests
capture_one_read() {
  python -B -c 'from historical_reader import launch; import sys; launch(["-m","first_read.capture",*sys.argv[1:]])' \
    --root "$ROUND" --pilot "$PILOT" --arm "$ARM" --boundary "$BOUNDARY" \
    --private "$PRIVATE/$ARM" "$@"
}
capture_one_read > "$PRIVATE/$ARM-capture.json"
```

After interruption, use `--receipt` with a separately retained SHA256 of
the complete file listing through the last verified document. The command
for that listing on the capture host is
`sha256sum bind.json doc-*.json | sha256sum`. After the 256th document,
check the complete hash against the final receipt. The first replay only
reads the single-query records. Use the full double-query archive for the
second command. Supply the published F2 or H2 aggregate digest as `OTHER_SHA`.

```bash
capture_one_read --receipt "$RECEIPT" --replay | cmp - "$PRIVATE/$ARM-capture.json"
capture_one_read --receipt "$RECEIPT" --replay --secondary "$OTHER_ARCHIVE" \
  --aggregate "$OTHER_SHA" > "$PRIVATE/$ARM-joined.json"
```

The join rechecks all 256 two-query records and computes the native
conversion checks on four documents at both widths. Repeat the join and
compare the output bytes. The public [checker](report.py) reads only
aggregate records. The [statistics](stats.py) resample complete documents
using the same indices as the intervention study. Keep all raw scores and
sources in private storage.
