# F2 ordinary 4K development terms

This private CPU capture binds the 10B-position F2 checkpoint at step 11778 to
the published [ordinary endpoint](../endpoint_correction/evidence/F2.json) and
[shared stage](../shared_stages/evidence/f2-11778.json). It scores the final
256 targets of each of 256 original 16,384-ID development rows using the
last 4,096 IDs. Both the native and pointer-disabled streams must reproduce
the archived CPU FP32 mean exactly on every row. The 4K and 16K aggregate
means and the training-report differences are checked against the ordinary
receipt before scoring.

The first 16 measurements are separate controls from the shared-text archive.
That panel starts **256 positions later** on the same source records.
Its final 3,840 input context IDs equal the end of the original rows and
its 256 labels follow them. Both archived per-token vectors and both means
must match exactly. These controls are excluded from the returned matrices.
Their source keys allow a caller to exclude the 16 overlapping ordinary
sources too. The remaining 240 sources still belong to development.

## Private operation

Run from `experiments/icml2027` in the historical CPU environment. Supply
canonical absolute directories for the training release root, pilot,
complete endpoint correction archive, complete F2 shared-stage archive
and both local tokenizer directories. Keep all six inputs immutable.
Use a fresh destination outside all six trees under a trusted, existing
parent with filesystem support for directory locks, hard links and fsync.
Keep logs and receipts separately under private custody.

```bash
args=(
  --arm F2 --step 11778
  --boundary e3b64b76268eebe4867c5109e8d5212e091ad61f9071829bb5876db4a9c54623
  --root "$ROOT" --pilot "$PILOT" --endpoint "$ENDPOINT"
  --shared "$SHARED" --primary "$PRIMARY" --base "$BASE" --private "$PRIVATE"
)
reader='import sys, historical_reader as h
h.launch(["-m", "ordinary_terms.capture", *sys.argv[1:]])'
python -B -c "$reader" "${args[@]}"
```

The historical launcher sets one thread, disables GPU visibility, and
installs the original cycle-four source snapshot. The loader checks
the old public file digests, complete private receipts, checkpoint identity,
source hashes, tokenizer digests, panel order and implementation hashes.
Tokenizer objects are released before a reader is built. Measurement
uses `shared_stages.capture.measure` with the original CPU BF16 inference
path and `shared_overlay.capture.Terms` to check both CE streams and labels.

The binding is entry 0. Entries 1 through 16 are the controls and 17
through 272 are the ordinary records. Each new entry has a prepared digest
followed by a verified receipt on stderr. Only the final digest goes to
stdout. Each receipt commits the entire sorted prefix using the same
SHA-256 file and name convention as the upstream archives.

After interruption, resume with the independently retained receipt of
the last complete prefix. If confirmation stops after publication, a
retained prepared digest can authenticate that exact prefix on readback.
Gaps, extra files including interrupted temporary writes, mismatched
receipts and changed inputs halt recovery. Preserve such directories for
manual inspection. Never derive a replacement witness from their contents.
A complete archive requires 273 files in a mode 0700 directory. Files must
be owned by the current user with mode 0600 and a single link.

```bash
python -B -c "$reader" "${args[@]}" --receipt "$PREFIX"
python -B -c "$reader" "${args[@]}" --receipt "$FINAL" --replay
```

## Replay API

In a verified `historical_reader.launch` child, use the following call.
It verifies the full checkpoint byte hash and training records, reproduces
the source joins and validates the stored CE terms with the original FP32
reduction. Replay cannot load a model, infer missing rows or write receipts.

```python
from ordinary_terms.capture import replay

docs, keys, losses, common = replay(
    root, pilot, endpoint, private, receipt,
    shared=shared, primary=primary, base=base, include_shared=True,
)
keep = [i for i, key in enumerate(keys) if key not in common]
assert len(keep) == 240
```

`docs` is an immutable little-endian uint32 array of shape (256, 16384).
`keys` lists the corresponding (domain, zero-based source index) pairs
in English, Chinese, math and QA order. Each of `losses["native"]` and
`losses["pointer_off"]` is an immutable float64 array of shape (256, 256)
containing the exact widened FP32 terms in nats for `docs[:, -256:]`.
A fresh FP64 reduction may differ from an archived FP32 mean. Omitting
`include_shared=True` returns just the first three objects.

Only the shared controls have previous token-level witnesses. On ordinary
rows, matching means alone cannot establish every token value. The archive
therefore binds the observed vectors and their original order to the new
external receipt. Keep all inputs and outputs private.

## Generated checks

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
python -B -m unittest discover -s ordinary_terms/tests -v
```

These tests exercise public pins and synthetic observer, recovery and
replay boundaries. Running the historical reader on authentic private
inputs remains a separate custodian operation.
