# Single-read 4K token losses

This private development diagnostic makes one pass over the same 256 rows
as [ordinary_terms](../ordinary_terms/README.md) for **one arm per process**.
Both readers predict the same final 256 IDs of the 4,096-ID crop with
the native copy pointer. Weights are fixed at step 11,778, seed 42, after
10B training positions.

| Arm | Execution | Required original CPU FP32 mean on each document |
|---|---|---|
| F1 | Native F1 | [First read](../first_read/README.md) `short.one` |
| F2 | F2 weights in the [single-read view](../first_read/score.py) | [Correction archive](../endpoint_correction/README.md) `short.neither` |

The original two-read F2 vectors come from a complete, externally pinned
ordinary archive. That replay verifies the training sidecars, checkpoint
bytes, 16K inputs, 4K labels, original CPU reductions and the 16 offset
controls. Each arm also verifies the independent F1 checkpoint, its full
archive and agreement on the input bytes and source order. Reopening the
same F2 correction receipt supplies its first-only means.

The observer requires one query over eight answer blocks. It records only
the four native 64-token CE returns and checks the exact label order
and FP32 mean. The pointer-disabled stream would need another four
projections and is omitted. The original means cannot authenticate token
values individually. Preserve the new externally witnessed receipts for that
purpose. There is no training, selection or held-out score.

## Private capture

Use the historical CPU environment from `experiments/icml2027`. Supply
canonical absolute input directories, immutable during capture and replay.
`ONE` is the original `one-F1-11778` archive, `ENDPOINT` is
`correction-F2-11778` and `ORDINARY` is the completed native F2 terms
directory. Other inputs follow `ordinary_terms`. Keep the arm-specific
output and external receipt log in separate fresh locations under an owned
private parent outside the inputs. Set `ARM` to `F1` or `F2` before building
the argument list.

```bash
umask 077
args=(
  --root "$ROOT" --pilot "$PILOT" --endpoint "$ENDPOINT" --one "$ONE"
  --ordinary "$ORDINARY"
  --ordinary-receipt 3d4b1b6d19065e17aa1d9c094b9414058d8485aeb26c3adfbe670b98f30743c0
  --shared "$SHARED" --primary "$PRIMARY" --base "$BASE"
  --private "$OUT/$ARM" --arm "$ARM"
)
reader='import sys, historical_reader as h
h.launch(["-m", "single_terms.capture", *sys.argv[1:]])'
python -B -c "$reader" "${args[@]}"
```

The launcher selects the historical code, offline CPU BF16 inference and
one math thread. Capture writes a binding and 256 ordered document files
under a mode 0700 directory. Each mode 0600 file uses the original synced
write, readback and cumulative SHA-256 convention. Record prepared and
verified prefix receipts from stderr separately. Stdout carries the final
receipt. On interruption resume only against the independently retained
digest of the exact prefix. A prepared digest can verify a write interrupted
after file publication. Stale digests, extra files, links, gaps or a
different arm halt recovery. Preserve unresolved interruptions for review.

```bash
python -B -c "$reader" "${args[@]}" --receipt "$PREFIX"
python -B -c "$reader" "${args[@]}" --receipt "$FINAL" --replay
```

## Replay for a local scorer

From a `historical_reader.launch` child use

```python
from single_terms.capture import replay

docs, keys, losses, common = replay(
    root, pilot, endpoint, private, receipt,
    arm=arm, one=one, ordinary=ordinary, ordinary_receipt=ordinary_receipt,
    shared=shared, primary=primary, base=base,
)
keep = [i for i, key in enumerate(keys) if key not in common]
assert len(keep) == 240
```

Replay verifies complete receipts and source material without model
deserialization, inference or archive writes. `docs` contains the original
256 × 16,384 little-endian uint32 IDs. `keys` and `common` are the original
source keys and 16 shared-source exclusions. Keep 60 sources per domain
after exclusion. `losses["native"]` contains the requested one-read arm and
`losses["f2_native"]` contains the original two-read F2 reference. Both
are immutable 256 × 256 float64 arrays of exactly widened FP32 nats for
`docs[:, -256:]`. Keep all rows and terms private.

## Generated checks

```bash
python -BS -m unittest discover -s single_terms/tests -v
```

The lightweight suite uses invented records and public pins. The optional
numerical check requires the original Torch environment. It compares both
tiny generated readers against the original scoring functions and tests
hook removal on interruption.

```bash
python -B -c 'import historical_reader as h
h.launch(["-m", "unittest", "discover", "-s", "single_terms/tests", "-p", "native_checks.py", "-v"])'
```
