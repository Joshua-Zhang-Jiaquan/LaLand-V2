# Training with two queries and predicting with one

[Exploratory protocol](DESIGN.md) · [Both corrections at fixed weights](../endpoint_correction/README.md) · [Four training paths](../reader_interaction/README.md)

[Paired results](TABLES.md) · [F1 and F2 evidence](evidence/F1.json)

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
