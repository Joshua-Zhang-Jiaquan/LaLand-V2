# Matched confirmation training

This opt-in runtime trains one arm for one approved interval on a single node with eight H100s. It never submits jobs, chooses finalists, advances to another stage or accesses a confirmation test panel. The operations owner schedules both arms under the shared 32-card limit. There is no approved real roster in this package.

## What changes for confirmation

Use one frozen executable release for all six 200M runs and every training width. The case-free protocol is `paired-training-v1`. A second, independently approved permit binds the maximum update of each invocation.

* Labels 42, 43 and 44 select separately shuffled physical batches and row slots. Each seed pair sees the same rows at the same updates. Every original batch keeps its task, domain, answer and evidence composition. The registration includes the full realized order digest from `confirmation_schedule`. The old label-only digest fails validation.
* Initialization, order, corruption and training latent noise occupy separate random-key ranges. Initialization uses the registered root on every rank. The global row slot supplies corruption and latent keys across packed or streamed placement. The training row log commits the ordered physical slice and both stochastic intervals at every update. The log contains no token payloads.
* Each student's training-only diffusion method uses Philox4x32-10 at absolute latent offsets. Evaluation keeps the historical Gaussian generator. The same frozen projection, teacher identity, parameter names, optimizer, masks, normalization, LR schedule and gradient synchronization rules continue to apply. AR and masked students can score different targets while consuming the same physical rows.
* The immutable base source IDs remain in the native sidecars for compatibility with the observer. Additional fields `confirmation` and `order` bind the full runtime, registration, pair, teacher and realized input identity. New grant hashes are appended to `grants`. The later-stage review also commits the physical order and normalized arm variant.
* The adapter in `binding.py` creates private Python function objects with explicit dependencies. It retains the registered bytecode of the proposal check, update, backward and refinement functions. A missing global dependency is an error. There is no process-wide replacement of the trainer, architecture or evaluator.
* A new confirmation run always starts at update 1. This module rejects screen, finalist and transfer registrations. Seed 45 remains reserved by the scheduling library for a separately reviewed transfer pair.

## Registration and approvals

Run from the approved release with `experiments/icml2027`, `experiments/hl-block200` and the release root on `PYTHONPATH`. The source contract checks the dependencies of `phase_d_parent`, `long_dev131`, `staged_training` and `confirmation_schedule`. Keep the operation packets and release manifest outside the source package. The existing screen launcher must never dispatch these parent specifications through its generic training module.

1. Prepare the public packet described by `phase_d_parent`. Use the new packet protocol above. Add the output of `python -m confirmation_training describe --release-sha256 RELEASE` as `intent.execution`. For every seed, set `intent.runs[seed].order` to `intent.execution.schedules[seed].order`. The release SHA is the file digest of the complete verified `files.sha256` manifest. It covers the new runtime and scheduling package. Exclude all held-out identifiers and private case pins.
2. Independently register `confirmation.contract.intent_id(intent)` and the canonical packet digest. `propose` verifies the frozen development decisions, full screen roster, finalist ranking, paired model identities, clocks, eligibility and six-run reservation. It writes a new proposal outside operations locks. Approval is an external step.
3. Verify the reviewed lock and use `prepare` to write one new permit outside the results tree. The permit includes every predecessor grant and the required checkpoint and gate pins by digest. Approval and the live resource check are external. Only a worker under the operations owner's control should execute `run`.
4. After a clean exit, use `inspect` against that same permit before any subsequent job. Archive its aggregate result. A successful scheduler exit can mean a failed scientific gate.

All SHA arguments are lowercase hexadecimal strings. The packet and intent use the canonical JSON hash. Proposal and permit files use exactly the canonical JSON bytes, without a trailing newline. For measured profiles, boundaries and checkpoints, use the returned SHA of the original receipt or payload. The native 65K qualification uses its original file serialization.

### CLI contract

The following examples use Bash arrays. The source archive, proposal, permit and checkpoint pins come from the independent review.

```bash
reg=(--packet "$PACKET" --registered "$INTENT_SHA" --expected "$PACKET_SHA")
python -m confirmation_training propose "${reg[@]}" --out "$PROPOSAL"
locked=("${reg[@]}" --lock "$LOCK" --approved "$LOCK_SHA")
python -m confirmation_training verify "${locked[@]}"
arm=("${locked[@]}" --results "$ROOT" --run-id "$ID")
python -m confirmation_training prepare "${arm[@]}" --width 16384 --until 120 --out "$GRANT"
permit=("${arm[@]}" --grant "$GRANT" --grant-sha256 "$GRANT_SHA")
# On a separately approved node only. Supply --teacher FILE for a registered latent arm.
torchrun --standalone --nnodes=1 --nproc-per-node=8 --max-restarts=0 \
  -m confirmation_training run "${permit[@]}" --data "$DATA"
python -m confirmation_training inspect "${permit[@]}"
```

`ROOT` contains separate `parent16/ID`, `parent65/ID`, `preflight/ID` and `staged/ID` directories. The worker writes only the active training directory. The existing observer owns `preflight/ID`. A fresh 16K permit omits every predecessor pin. Every later permit includes `--checkpoint-sha256` for the last committed checkpoint, including pauses. Use `--qualification-sha256` only for continuation beyond that width's profile. Retain the original clearance across pauses and profile continuation. Only 65K accepts `--policy`, defaulting to the frozen streamed policy.

| Width | Profile stop | Endpoint | Required `--clearance-sha256` |
|---:|---:|---:|---|
| 16,384 | 120 | 8,834 | None |
| 65,536 | 8,954 | 10,882 | Passed 16K boundary |
| 131,072 | 11,002 | 11,394 | Passed separate `long_dev131/complete.json` receipt |
| 262,144 | 11,514 | 11,650 | Passed 131K boundary |
| 524,288 | 11,770 | 11,778 | Passed 262K boundary including the second 131K check |

The alignment update at 8,834 uses 16 rows of width 15,936. The final cursor is exactly 10,000,000,000 positions. Each profile includes 20 warmup and 100 measured updates. The second update at each width replays the first committed checkpoint. The comparison checks losses, clipped gradients, parameter values and both AdamW moments. A peak board fraction at or above 0.968 stops execution. There is no automatic batch, policy or model fallback.

`inspect` returns run ID, width, requested stop, step, checkpoint SHA, receipt SHA, trainer GPU hours and review flag. Its status determines how to interpret that receipt.

| Status | Meaning |
|---|---|
| `paused` | Committed checkpoint for an independently approved restart. Receipt SHA is null. |
| `profile` | Review the returned qualification SHA before approving more updates. |
| `passed` | A phase boundary passed. The next width still needs separate approval. |
| `preflight_required` | The 65K model is pending the separate development-only 131K receipt. |
| `blocked` | The development gate failed. No promotion is permitted. |
| `complete` | All five boundaries passed and the 10B checkpoint is ready for review. |

A pause file in the active output directory or the operations deadline causes a checkpointed stop. A failed exit, altered ledger prefix, stale grant, wrong digest or uncommitted history prevents automatic recovery. Reconcile a failed operation separately before any new authorization. Never discard the failed attempt's accounting to obtain an eligible cursor.

The trainer clock carries forward across all widths. The 131K observer has a distinct GPU-hour charge. Teacher preparation is recorded once per teacher identity in the lock. The trainer-hour crossing target stays unchanged for latent arms. `receipts.crossing` verifies paired physical input identity in addition to the original `phase_d_parent.replay.crossing` constraints.

## Validation scope

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
python -m pytest --import-mode=importlib -q experiments/icml2027/confirmation_training/tests
```

Synthetic tests use miniature CPU students, a frozen miniature teacher, both native objective paths, simulated placements for each of eight ranks, and an invented three-by-three linear model for the complete 11,778-step ledger. The timeline uses invented telemetry and no training corpus. This establishes control flow and replay behavior only. GPU memory, CUDA Philox equivalence, multi-process NCCL behavior, training throughput and model quality still require an approved hardware qualification.
