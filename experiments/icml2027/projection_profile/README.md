# Generated S17 projection-gradient comparison

This isolated operator experiment asks whether the [direct FP32 derivative](../projection_grad/README.md) saves peak CUDA memory or full-update time over [streamed cast reuse](../stream_cast/README.md). Both arms use one detached BF16 prefix per row. The experiment accepts only [generated S17 inputs](../transfer_qualify/fixture.py), seed 45, 1,011,829,793 parameters, 32 × 16,384 positions per update and eight H100s. There is no corpus, teacher file, external checkpoint, validation split, scheduler integration, release change or promotion path.

## Numerical and measurement contract

1. Each fresh process group runs one arm. Verify the external release and permit, loaded code, runtime, config, 270 trainable tensors, generated trajectory, rank order and eight unique device identities. Require one CPU thread per rank. The per-process allocator cap is 94.7% of the device and conservative board peaks must stay below 96.8%.
2. On every rank take one untimed derivative in each mode at width 512. Record allocated bytes before backward, peak allocated and reserved bytes, a board estimate and the full gradient digest. Check the entire active prefix against the shared BF16 input gradient, signed zero and 250 zero tail rows. Incremental live peak is a CUDA measurement distinct from the earlier CPU allocation sums. Both zero savings and regressions are reportable.
3. Build an unmodified [cast model](../stream_cast/candidate.py) and run updates 1 and 2, restore step 1 including RNG, and repeat step 2. Require byte-identical metric, gradient, optimizer and model replay. Reclaim probe and baseline objects between stages, including a weak-reference check, synchronization, cyclic collection and allocator cache release.
4. Start a fresh student with the same seed and fresh counters. Both treatments use the same [counting edge](projection.py) and [native update adapter](../stream_update/adapter.py). The cast branch delegates to the existing cast attached to a fresh active slice. The padded branch uses a fresh full-table view and the existing direct padded backward. Each derivative remains independent, including FP32 accumulation with the tied embedding. The student must reproduce the plain model's complete three-update prefix before continuing.
5. Continue through step 120. Record per rank per physical update the cast count, original CE entries, replay entries, projected positions including replay, and actual derivative executions. The untouched baseline records null for the additional derivative witness. Each measured arm must have 484 casts per rank and exactly one derivative execution per original CE entry. Check every scalar loss, norm, address, learning rate and count. Compare full typed model, gradient, parameter-group and AdamW fingerprints at initialization, step 1, step 2, restore, repeated step 2 and endpoint as applicable. An exact mismatch ends the comparison, including nondeterministic baseline replay. Interior gradients are not all recorded.
6. Compare chronological receipts on identical ordered hardware under the same allocation and deadline. Time synchronized slowest-rank full updates 21–120 only. The [paired timing rule](../stream_update/evidence.py) requires at least 2% greater throughput and a positive lower 95% bound from 10,000 paired resamples of ten aligned ten-update blocks. A second allocation in reversed order is required to count repetition. Retain slowdowns and incomplete GPU-busy coverage. This descriptive test covers the 16K streamed path only. It cannot establish longer-context performance, language quality, calibration or transfer eligibility.

## Resource accounting and authorization

Only the operations owner can authorize work in an existing one-node allocation. Independently reconcile the 32-H100 shared cap including queued commitments and the pilot, priority 4, phase funds, reservation, device identity and remaining time. Issue one externally pinned permit per invocation. A digest authenticates bytes against an independently trusted pin. The worker cannot authenticate the operator or the scheduler.

Each path includes the two isolated derivatives, the three-update baseline, 121 student updates including replay, and two serial step-one save/restore cycles. At an illustrative 13,028 positions/s, 124 physical updates alone cost about 83 minutes or 11.1 H100-hours per path, 22.2 per pair and 44.4 with reversal. Add startup, hashing, synchronization, storage, failed attempts and shutdown. Allow 12,138,812,868 tensor bytes per snapshot plus 32 MiB serialization overhead and 32 MiB receipt headroom. Only one snapshot lives at a time. The worker checks free space before the probe and both saves. The receipt reports preflight time, elapsed worker H100-hours, both snapshot writes, the larger snapshot and update memory peaks. Elapsed time includes preflight through final source verification. Charge actual scheduler time separately, including process launch, publication and teardown. Check deadlines between operations and enforce an external hard stop in case one stalls. Leave five minutes for shutdown.

The permit is owner-only canonical JSON as defined by [contract.canonical](../long_training/contract.py), with exactly these fields.

| Field | Required value |
|---|---|
| `version` | `s17-generated-projection-gradient-v1` |
| `mode` | `cast` or `padded` |
| `allocation` | SHA-256 of the independently reviewed allocation record, common to a pair |
| `release` | SHA-256 of the immutable [archive](../ops/controller.py) manifest `files.sha256` |
| `output` | `contract.digest(str(out))` of the new, absolute, resolved output directory name |
| `not_before`, `deadline` | Integer Unix seconds within the reviewed allocation |
| `preflight_seconds` | Positive integer limit from worker entry through the untimed baseline and cleanup, fitting before the shutdown margin |

## Reproduction

Use these paths from the repository root for generated CPU checks. CUDA code is unexercised by the CPU tests. The lifecycle test uses a tiny real CPU optimizer with stand-ins for devices, timing and distributed collectives.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CUDA_VISIBLE_DEVICES="" python -m pytest --import-mode=importlib -q experiments/icml2027/{projection_grad,projection_profile,stream_update}/tests
```

For a separately authorized operator path only, use the same exports from the immutable release root. Use a new output below an existing owner-only directory outside the release. Record the printed digest independently and retire interrupted slots. The local generated checkpoint is removed on orderly exit.

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=8 --max-restarts=0 \
  --module projection_profile run --out "$OUT" --permit "$PERMIT" \
  --permit-sha256 "$PERMIT_PIN" --release-sha256 "$RELEASE_PIN"
```

Retain `control-stream/projection-comparison.json` for cast and `candidate-stream/projection-comparison.json` for padded under the respective roots. Keep all raw receipts, permits, pins and failure logs private. Review in the identical archive and software build. Supply either two paths for a preliminary result or four in chronological order, with independently recorded pins in matching order.

```bash
CUDA_VISIBLE_DEVICES="" python -m projection_profile review --release-sha256 "$RELEASE_PIN" \
  --path "$A" "$B" "$C" "$D" --sha256 "$RA" "$RB" "$RC" "$RD" \
  --permit-sha256 "$PA" "$PB" "$PC" "$PD"
```

Every result remains synthetic, unapproved and ineligible for dispatch or hardware qualification. Publish only aggregate outcomes reconciled against the external ledger.

## Local check on December 29

All 34 checks in this package passed. The combined run with the projection and streamed-update suites passed all 85 tests, including those 34. Two independently assembled source trees had 615 deployed files each and the same manifest SHA-256, `7357996c6c8bb39be8eb798284080ce20da00895e16621e3ca2a2e5d7da12713`. Check the manifest of the specific revision containing this report. Adding another experiment changes the manifest.

Both source checks built the reference and the two treatments on the PyTorch meta device, matched all state entries, confirmed 1,011,829,793 parameters and all 120 generated update addresses, rejected a foreign module and rechecked the source. The second check was interrupted under shared host memory pressure, then repeated from the beginning on its unchanged archive. These checks allocate no model weights on an H100. There is no measured CUDA peak, speed ratio or training recommendation yet.
