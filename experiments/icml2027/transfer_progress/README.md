# Resume the frozen P2 transfer capture

This is an optional single-process wrapper around the [original CPU
capture](../frozen_transfer/README.md). It keeps the original 480 generated
quartets, witnessed 192-update fit, five passes per fresh quartet and final
manifest format. It cannot recover work done before receipts were enabled.

## Run

Use a canonical private parent on a little-endian host with directory locks,
hard links and directory fsync. Set `FIT` to the original absolute P2 witness,
`CACHE` to a new absolute progress directory and `NEW` to a different fresh
absolute output directory. From `experiments/icml2027` run

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P2=0acc0cd1cf34889f40eebfc0f6b2df784bb34a27bb6b392b44fa47d75a951049
python -B -m transfer_progress --source "$FIT" --sha256 "$P2" \
    --progress "$CACHE" --out "$NEW"
```

Record each flushed `transfer-receipt COUNT SHA256` line from stderr in a
trusted private log outside both directories. To resume, set `LAST` to the
digest from the latest durable line and append `--resume "$LAST"` to the
same command. If zero shards were committed, omit `--resume`. Use a fresh
output path if interruption left a partial final directory. The original
manifest digest alone goes to stdout after readback.

Never derive the resume pin from a directory being verified. A stale or
absent pin fails closed. If a writer dies between publication and external
logging, reconstruct a fresh directory containing only the earlier, separately
witnessed prefix and use its last pin. A leftover unpublished staging file is
ignored after metadata checks. A hard-linked or malformed file blocks reuse.
Use one trusted owner and no concurrent file changes.

## Evidence

The owner-only directory contains one 0400 file per 24 quartets. Each
receipt includes the unscored FP32 features, native page order and cumulative
binary64 control errors. It binds the preceding receipt, panel order, reader
and source commitments, adapter bytes and payload. Files publish without
overwriting prior receipts. A 480-quartet chain occupies about 4 MiB.

Every invocation validates the whole prefix against its external digest,
checks the ordered addresses and independently replays the original fit
and restore. Both signatures must match before measurement, at each new
boundary and before scoring. Only missing quartets run the original
observation. The original label pass starts after a complete disk readback.
No labels, optimizer state, input tokens or checkpoint enter the cache.
Keep all files private. This adds no training credit or model-selection role.

The standard-library simulation exercises interruption at 312, complete
resume, corruption, signature checks, private file modes and output parity
using inert features. It does not measure a neural reader.

```sh
python -BS -m unittest discover -s transfer_progress/tests -v
```
