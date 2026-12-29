# Synthetic 1B transfer profile

This package measures whether a previously approved candidate and control can
execute the first 120 updates of their 16K transfer schedule on one eight-H100
node. A future operator must supply the approved confirmation decision, an
independent time reservation and a pinned release. Nothing here books hardware,
chooses a pair, reads a corpus, loads real weights or authorizes training.

## What each path exercises

[The worker](worker.py) uses the seed-45 transfer recipe and
[the confirmation update adapter](../confirmation_training/runtime.py).
The 1B models have width 1,536, 24 query heads, four K/V heads and 512-wide
embeddings. The research family uses 20 encoder and 16 denoiser layers before
any hierarchy collapse. The standard controls use 36 layers. The selected
variant determines the actual graph. Each rank runs FP32 parameters, BF16
autocast, fused AdamW, 64 MiB DDP buckets and gradient bucket views.

| Path | Rows per forward per rank | Backward passes per rank | Settings |
|---|---:|---:|---|
| packed | 4 | 1 | Three plain rows and one linked row. Retention policy `[1, 1024, 60]` |
| stream | 1 | 4 | Segment 4,096 and group 16. DDP synchronizes on the fourth backward |

[Generated rows](fixture.py) use a separate NumPy PCG64 stream per physical
index. The seed-45 schedule orders the rows before rank placement and assigns
the real corruption and latent keys. Each global update has 32 rows of 16,384
positions. Eight rows each have 16 synthetic four-token answers with earlier
key/value evidence. The other 24 rows are plain. The digest covers 62,914,560
clean positions per path, answer masks, evidence metadata, physical indices and
the 120 address commitments. Labels use the native training target function.
A latent arm receives a generated, frozen 199,635,840-parameter legacy teacher
with seed 13,370,271. The arm's `teacher_sha256` field identifies the teacher
intended by the future training recipe. The synthetic teacher has a distinct
sampled initialization digest in its private receipt.

After update 1, rank zero writes a fresh bound snapshot of student, optimizer,
step metadata and each rank's CPU and CUDA RNG. The first execution of update 2
collects operator counts, logical bytes, allocation peaks, correction diagnostics
where applicable and BF16 projection witnesses. All ranks verify and restore
the same snapshot and replay update 2 without the trace. A mismatch aborts.
Checks include losses, gradient norm, sampled clipped derivatives, parameters,
Adam moments and steps, using the existing replay tolerances of 0.002 relative
and 0.00001 absolute. Sampling covers at most 16 entries per tensor. The
snapshot itself is checked with a full SHA-256. The profiler counts the clean
replay in the 20 warmup updates. It summarizes updates 21–120 separately.

| Scope | Retained updates | Executed updates | Retained positions | Executed positions |
|---|---:|---:|---:|---:|
| One role and path | 120 | 121 | 62,914,560 | 63,438,848 |
| Four serial paths | 480 | 484 | 251,658,240 | 253,755,392 |

## Independent admission

The future immutable archive needs the confirmation runtime manifest, the four
extra packages from [transfer registration](../transfer_training/registration.py)
(`claim_audit`, `costing`, `transfer_readiness` and `transfer_training`) and
the seven top-level Python files in this package. Use the same approved archive
for all four paths and the independent CPU replay. Keep tests and documentation
out of its source manifest. The release pin is the SHA-256 of `files.sha256`.
The producer pin covers the top-level Python files of this package and
`transfer_readiness`. The runtime pin covers frozen confirmation dependencies.
Use `identify` from a clean integrated checkout to reproduce the expected pins.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 python -B -m transfer_qualify identify
```

The [permit reader](protocol.py) accepts an externally reviewed canonical JSON
document and its independently held SHA-256. Canonical bytes use
`long_training.contract.canonical`. Files are limited to 32 MiB each. No
producer command issues a permit.

| Permit field | Required content |
|---|---|
| `protocol` | `transfer-profile-permit-v1` |
| `registration` | Serialized confirmation Registration with its packet, approved lock and independent digests |
| `review` | Case-free aggregate evidence for all three paired seeds |
| `handoff`, `decision_sha256` | Explicit approved transfer decision and its canonical digest, bound to the registered selection, review and variants |
| `release_sha256`, `runtime_sha256`, `producer_sha256`, `input_sha256` | Reviewed release and the three commitments from `identify` |
| `window` | Integer Unix `not_before` and `not_after`, integer `path_seconds`, external `allocation_sha256`, and `scratch_sha256` equal to `c.digest(str(root))` for the agreed absolute path |

The window and each individual path must allow more than 180 seconds. A worker
observes the earlier of the path cap and window end, checks wall and monotonic
time at boundaries, and reserves the last 180 seconds. External admission must
enforce the hard stop and cover startup, teardown, stalls and failed attempts.
Those costs are outside the retained-row throughput profile. At most one path
is admitted in the private directory at a time. With external enforcement the
four serial attempts consume at most
`8 × min(4 × path_seconds, not_after − not_before) / 3600` H100-hours.
A hash checks identity. It cannot establish that an outside approval was genuine
or that an independent ledger captured the full cost.

## One independently authorized path

A separate operator supplies an empty, owner-only, mode-0700 absolute directory
outside the release. Use local storage visible to all eight ranks with reliable
exclusive file creation, locking and enough capacity for the largest selected
snapshot plus at least 32 MiB overhead. One example 1B snapshot is about 12.16
GB. Each rank verifies the full snapshot before mapping its CPU tensors and
restoring optimizer and RNG state. This is substantial I/O. The snapshot is
unlinked after all ranks restore it. A hard interruption can leave a private
partial slot, which blocks further attempts. The package never consumes a
preexisting checkpoint. Keep logs outside the scratch root.

The worker requires one NCCL node with eight full H100s, each with 75–81 GiB
reported memory, capability 9.0 and BF16 support. It sets the per-process
allocator fraction to 0.947 and stops on a measured board fraction of 0.968 or
higher. There is no automatic retry, repacking, fallback or selection. Run one
role and mode per invocation only within the external reservation.

```sh
torchrun --standalone --nnodes=1 --nproc-per-node=8 --max-restarts=0 \
  --module transfer_qualify run --root "$ROOT_DIR" \
  --permit "$PERMIT" --permit-sha256 "$PIN" --role "$ROLE" --mode "$MODE"
```

The two roles are `candidate` and `control`. The two modes are `packed` and
`stream`. Each success writes a single `<role>-<mode>/receipt.json` under the
agreed root. Retain the four reported SHA-256 values independently. Each
`transfer-profile-receipt-v1` binds the permit, decision, recipe, slot, device
descriptors, generation samples, distinct scratch digest, elapsed time,
120 update rows, trace and restart evidence.

## CPU assembly and independent replay

```sh
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1
set -- --root "$ROOT_DIR" --permit "$PERMIT" --permit-sha256 "$PIN" \
  --candidate-packed "$CANDIDATE_PACKED" --candidate-stream "$CANDIDATE_STREAM" \
  --control-packed "$CONTROL_PACKED" --control-stream "$CONTROL_STREAM"
python -B -m transfer_qualify assemble "$@"
python -B -m transfer_qualify verify "$@" --calibration-sha256 "$CALIBRATION_PIN"
```

The verifier checks all four external pins, prior decisions and identical
initialization samples within each pair of paths. It checks matching hardware
descriptors and nonoverlapping intervals, including agreement within one
second between wall and monotonic durations. Each cumulative charge must cover
the update's maximum rank time plus the extra observed step-2 time, within
10 microseconds. The elapsed times bound the row charges. The trace digest,
eight worker records, logical topology, sampled gradient counts, mass checks,
schedules, labels and recomputed profiles must all match. CPU assembly calls
[the independent consumer](../transfer_training/calibration.py) and writes
`calibration.json` exactly once. Verification rebuilds the same canonical bytes
against a separately supplied calibration digest. The report exposes
`calibration_sha256`, `aggregate.producer_sha256` and `aggregate.release_sha256`.

The result is a `transfer-path-v1` synthetic 16K calibration. Its measurements
can inform capacity planning. They cannot establish language quality, real
teacher behavior, real-corpus speed, long-context feasibility, serving cost,
eligibility for transfer or a successful 10B-position run. A failure on any
path leaves calibration incomplete.

## CPU-only regression suite

```sh
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -B -m pytest -q --import-mode=importlib \
  -p no:cacheprovider experiments/icml2027/transfer_qualify/tests
```

Tests cover miniature BF16 student and synthetic teacher updates, CPU restart
and RNG restoration, real-size meta shapes, and all eight simulated rank
placements through the native update wrapper with stand-ins for communication
and logits. Approval documents, clocks, hardware descriptors and receipt
measurements in the tests are artificial. CUDA kernels, NCCL and full-size
device execution remain unverified.
