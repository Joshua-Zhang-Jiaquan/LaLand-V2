# Generated S17 lexical replay comparison

Does saving the ordered lexical shortlist for a single row reduce full training update time? This isolated profile uses only the [generated transfer fixture](../transfer_qualify/fixture.py). Both arms reuse [one BF16 vocabulary cast per streamed row](../stream_cast/candidate.py) with the original backward. Neither arm uses the padded projection derivative. The profile has no corpus, validation inputs, external model weights, scheduler integration or promotion path.

| Fixed setting | Value |
|---|---|
| Model | S17 lexical, seed 45, 1,011,829,793 parameters, 270 trainable tensors |
| Active vocabulary | 248,070 entries |
| Worker | One node, eight H100 80GB devices, one CPU thread per rank |
| Update | 32 rows × 16,384 positions, four streamed rows per rank, 524,288 positions globally |
| Checkpointing | Four 4,096-position segments in one group per row |

## Treatment and checks

`native` calls the [lexical selector](../architecture/lexical.py) during forward and each backward reentry. `saved` builds the [shortlist](../route_replay/plan.py) once per clean row in 4,096-position tiles and reuses it at those same calls. The payload contains 16 ordered signed 16-bit page IDs per 32 positions, or 16,384 bytes per row. K/V, archive, copy head, CE, optimization and data order stay fixed.

1. Validate the pinned release, loaded modules, software, generated addresses and model inventory. Check rank order, eight distinct device identities, the 94.7% allocator cap and a conservative board peak below 96.8%.
2. Outside the timing window, compare each native shortlist at full integer width with the saved ranks widened to int64. Check all 16 entries, including missing ranks and causal bounds. Each rank checks two [CPU controls](../route_replay/timings) and its 480 assigned rows. That covers 31,457,280 generated rank entries across eight devices. Require each rank's SHA-256 of the little-endian int16 payload to match a [fixed CPU reference](probe.py) as well as each other attempt. A shared error in the two GPU treatments must fail this check.
3. Run the unmodified cast model through updates 1 and 2, restore update 1 including RNG from local scratch and repeat update 2. Check exact replay, release the model and verify reclamation. Repeat with a fresh [instrumented student](student.py) and require identical prefix losses, work, clipped gradients, parameters and AdamW state before proceeding through update 120.
4. Record casts, original CE calls, replay calls, projected positions including replay and the following selector counts per rank per physical update. The plain prerequisite has a null route field. Validate each row before summing. Cumulative payload bytes count four successive row lifetimes. Use device measurements for memory peaks.

| Mode | Whole-row plans | Forward calls | Replay calls | Cumulative payload bytes | Plan backward hooks |
|---|---:|---:|---:|---:|---:|
| `native` | 0 | 16 | 16 | 0 | 0 |
| `saved` | 4 | 16 | 16 | 65,536 | 4 |

Each measured arm requires 484 casts per rank including the extra replay. Compare the two arms' vocabulary work, input identities, objectives, gradient norms and learning rates at every update. Require matching typed state digests at initialization, steps 1 and 2, restore, repeated step 2 and step 120, including optimizer parameter groups, moments and gradients when applicable. Intermediate gradients are checked by norm between these boundaries. A mismatch invalidates the comparison.

## Decision and budget

Use a fresh process group and separate output root per arm. Within a pair require chronological, nonoverlapping runs on identical ordered hardware with the same allocation and deadline. Time the [native full update](../training/train.py) on the slowest rank for steps 21–120, including route construction, replay and optimizer work. Exclude preflight, warmup, restored replay, snapshot I/O and evidence hashing. Apply the [paired rule](../stream_update/evidence.py) separately to each pair. Require `sum(native_seconds) / sum(saved_seconds) - 1 >= 0.02` and a positive lower 95% bound from 10,000 paired resamples of ten aligned ten-step blocks with seed 20271229. A second independent allocation with order reversed must also pass for a repeated result. Report regressions and failed runs. This generated comparison cannot authorize hardware qualification, training dispatch or language quality claims.

Each arm executes three prerequisite updates and 121 student updates, totaling 65,011,712 positions. Using the [illustrative budget rate](../projection_profile/README.md) of 13,028 positions/s gives about 83 minutes or 11.1 H100-hours per arm for updates alone, 22.2 per pair and 44.4 with reversal. Add launch, source checks, two controls per device, all 3,840 generated row probes, synchronization, saves, recovery, failed attempts and shutdown. Reconcile actual scheduler time separately. Two serial scratch saves each require 12,138,812,868 tensor bytes plus up to 32 MiB overhead. Reserve an additional 32 MiB for the receipt. Only one snapshot lives at a time. Enforce the external hard stop in addition to worker deadline checks and leave five minutes for shutdown.

## Operator contract

Only the operations owner can authorize a run. Verify the shared cap of 32 H100s including the pilot and queued work, priority 4, available funds, reservation, devices and remaining time. Issue a separate owner-only [canonical JSON](../long_training/contract.py) permit per arm with these exact fields and an independently trusted SHA-256 pin. The worker can verify bytes against a pin. It cannot authenticate the allocation or operator.

| Field | Value |
|---|---|
| `version` | `s17-generated-lexical-replay-v1` |
| `mode` | `native` or `saved` |
| `allocation` | SHA-256 of the reviewed allocation record, shared within a pair |
| `release` | SHA-256 of the immutable archive's `files.sha256` manifest |
| `output` | `contract.digest(str(out))` for the fresh, absolute, resolved output path |
| `not_before`, `deadline` | Integer Unix seconds within the allocation |
| `preflight_seconds` | Positive integer limit from entry through baseline cleanup within the shutdown margin |

## CPU reproduction

From the repository root, run the package checks. They exercise real CPU rank digests, a tiny two-step BF16 trajectory, receipt mutations and a CPU lifecycle rehearsal with real scratch I/O and stand-ins for timing, devices and collectives.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
CUDA_VISIBLE_DEVICES="" python -m pytest --import-mode=importlib -q -p no:cacheprovider experiments/icml2027/route_profile/tests
```

### Reproduce all 31,457,280 rank entries

The [independent scalar implementation](tests/test_oracle.py) reconstructs the 128-batch seed-45 order and all 3,840 used rows without the transfer loader. It uses the [scalar posting oracle](../route_replay/tests/test_causality.py), with a two-entry queue for each bucket and explicit overlap scores. The tensor path draws the same rows from the generated fixture, checks all integer ranks and causal bounds against the native archive and compares each rank's digest with the scalar reference. It processes four 4,096-position segments per row. A disagreement on even a missing entry invalidates the comparison.

```bash
export CUDA_VISIBLE_DEVICES=""
python -m route_profile.tests.test_oracle > "$PRIVATE/scalar.txt"
python -m route_profile.tests.test_oracle --tensor > "$PRIVATE/tensor.txt"
cmp "$PRIVATE/scalar.txt" "$PRIVATE/tensor.txt"
```

## Separately authorized operator invocation

Use the same exports from the verified archive root. Choose a fresh output below an existing owner-only directory outside the release. Retire interrupted slots and keep receipts, pins, permits and raw logs private.

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=8 --max-restarts=0 \
  --module route_profile run --out "$OUT" --permit "$PERMIT" \
  --permit-sha256 "$PERMIT_PIN" --release-sha256 "$RELEASE_PIN"
```

Record each printed digest independently. Supply paths to `control-stream/lexical-comparison.json` for native and `candidate-stream/lexical-comparison.json` for saved in chronological order, with corresponding receipt and permit pins. Review two receipts for a preliminary pair or four for repetition, using the same source and software build.

```bash
CUDA_VISIBLE_DEVICES="" python -m route_profile review --release-sha256 "$RELEASE_PIN" \
  --path "$A" "$B" "$C" "$D" --sha256 "$RA" "$RB" "$RC" "$RD" \
  --permit-sha256 "$PA" "$PB" "$PC" "$PD"
```

## CPU result

All 52 tests passed. The independent scalar and tensor programs matched on all eight ordered digests for the full 3,840 generated rows, or 31,457,280 entries. Under shared-host memory pressure the tensor run closed after six complete rank groups. We recomputed the last two groups separately and compared the concatenated records byte for byte with the single scalar run. No partial group contributed. The SHA-256 of the eight text lines including their final newline was `d4d31089fadea521eec7935012719e23d65713f2c2cb0a4172ce44e8443bd208`. This tests the selection arithmetic at the intended input shape. CUDA correctness, full-model state equivalence, board peaks and speed remain unmeasured.

The committed source at `3f4bbb09b30a17bf28c636a26fcaaf7c051bb84b28053253acc17e2f86ddc571` also passed a separate archive rehearsal. The controller and worker each verified the 729-file manifest with SHA-256 `a4380e3aa111280ddb0e7e50291b0c6f623e8b64edc4b178724836b8b007cf74`. The model on the meta device had 270 trainable tensors and 12,138,812,868 checkpoint tensor bytes in each mode. This rehearsal did not read training examples, allocate an accelerator or issue an operator permit.
