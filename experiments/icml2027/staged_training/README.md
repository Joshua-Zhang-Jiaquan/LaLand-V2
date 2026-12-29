# Ordered continuation after 65K

This opt-in training worker takes a qualified step 10,882 checkpoint through up to three separately approved widths. It has no job dispatcher, standalone context measurement, held-out reader or automatic promotion. The only model evaluations occur within authorized training updates on the existing development panel. The 131K check on the frozen 65K endpoint must already exist.

The immutable parent uses commit `a6a18054ff59`. Build an externally reviewed release preserving its original Python dependencies alongside `long_dev131` from `5c5b88d` and `staged_training`. Include all original top-level Python sources under training, long_training, architecture, controls and evaluation, the two confirmation gate files and the four hl-block200 dependencies. The preflight verifier checks their content. Each plan commits both added packages, the original recipe, model source, teacher digest, parent state and the externally pinned release manifest. A reviewed scheduler must verify `files.sha256` and the approved digests before entry. The worker cannot determine whether a person approved an otherwise valid hash.

| Width | First | Replay | Mandatory profile stop | Last | Positions at last |
|---:|---:|---:|---:|---:|---:|
| 131,072 | 10,883 | 10,884 | 11,002 | 11,394 | 7,852,516,352 |
| 262,144 | 11,395 | 11,396 | 11,514 | 11,650 | 8,926,258,176 |
| 524,288 | 11,651 | 11,652 | 11,770 | 11,778 | 10,000,000,000 |

The stream preserves two rows per rank across eight BF16 H100s and the original global loss normalization, seed, ordering, LR horizon and AdamW moments. The approved recipe may select 2,048 or 4,096 tokens per segment and 1–16 per replay group. The default remains 4,096 and 16. The 65K whole-row policy ends at that boundary. No new kernel, archive type or fallback is enabled.

## Operator sequence

Set `PYTHONPATH` to the release's `experiments/icml2027`, `experiments/hl-block200` and repository root, in that order. Use private, non-overlapping parent, measurement, training-data and output paths. Keep a single staged output directory for all three widths. Give each width a separate new external plan file.

1. Run `python -m staged_training prepare` with the common paths below and `--width N --checkpoint-sha256 PARENT --clearance-sha256 CLEARANCE --release-sha256 MANIFEST`. For 131K, pin the exact step 10,882 checkpoint and `long_dev131/complete.json` digests from the reviewed handoff. For each subsequent width, pin the immediately preceding endpoint checkpoint and its `boundary-WIDTH.json` digest. This checks the full earlier sequence and verifies optimizer counters from a memory-mapped snapshot. Reusing the staged release is mandatory.
2. Once the new plan is independently approved, invoke `torchrun --standalone --nproc-per-node=8 --module staged_training run` inside the authorized allocation. Supply the common paths, `--plan-sha256 PLAN --data ROOT --until PROFILE_STOP` and the original `--teacher PATH` only for teacher-supervised latent diffusion. The worker stops after exactly 20 warmup and 100 measured updates.
3. Review the GPU measurements, memory margin, development and replay. Reconstruct the profile offline using `python -m staged_training verify` with common paths and `--plan-sha256 PLAN --kind profile --qualification-sha256 QUALIFICATION`. The digest identifies `qualification-WIDTH.json`.
4. On explicit approval, repeat the same training invocation with `--until LAST --qualification-sha256 QUALIFICATION`. This permits just eight more updates at the final width. The 262K endpoint runs the additional 131K development check only if its main gate passes.
5. Replay the endpoint offline by changing the verification arguments to `--kind boundary --boundary-sha256 BOUNDARY`, retaining the qualification digest. A failed gate blocks advancement. A successful terminal receipt finishes the exposure schedule. The research decision still requires independent review.

All operations accept these common paths.

```sh
--parent16 PARENT_16 --parent65 PARENT_65 --preflight MEASUREMENT_131 \
--out STAGED_OUTPUT --plan NEW_OR_REVIEWED_PLAN
```

## Evidence and recovery

The original parent directories stay read-only. The shared output holds the cumulative training history, a separate cost ledger, immutable plan and review receipts, protected checkpoints and private development reports. The 65K report keeps its original pending flag. The preflight verifier supplies the combined promotion decision only in memory for `confirmation.stages.review`.

The second update is measured with operator tracing, restored from the first checkpoint and replayed cleanly. The committed training history counts that update once. The comparator checks loss components, background, clipped gradients, parameters, AdamW moments and counters across all ranks. Dense arithmetic is checked at the actual stream width. Corrected-memory observers and peak board usage below 96.8% are enforced where applicable. GPU activity readings remain descriptive.

The cumulative trainer clock starts at the 65K ledger maximum. It includes charged attempts, replay, training-side evaluation and recovery. The separate preflight is added once in `combined_gpu_hours`. It stays out of the training clock used for matched-cost pins. Each receipt fixes the history and cost prefixes through its first successful all-rank restore. Offline verification also reports the latest ledger total, including later work and exit overhead. Scheduler provisioning, unrecorded time after a hard failure and upstream teacher-training charges require external reconciliation.

A `pause` file or the approved `STOP_EPOCH` requests a synchronized stop at a checkpoint. Reissue the same authorized operation after clearing the pause. Recovery uses only the latest published pointer, verifies AdamW, pins and release frontiers, and isolates uncommitted training rows. A changed prefix, lost checkpoint, damaged billing ledger or mismatched approval blocks resumption. Rank-local validation failures propagate before publication. Process loss or a failed CUDA collective still requires the launcher to terminate its peers. The first, replay, profile and final checkpoints of every width remain pinned in addition to inherited and matched-cost pins.

## Verification scope

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= \
python -m pytest --import-mode=importlib -q experiments/icml2027/staged_training/tests
```

The generated fixture uses the CPU preflight builder, invented manifests, a three-by-three affine map and simulated rank collectives. It checks the complete sequence, prior receipt replay after extension, failure holds, interrupted recovery, dense operator shapes, teacher placement and billing integrity. There is no real GPU or corpus result here. Long retrieval, dense attention and larger controls may still exceed the hardware or time budget. Every width retains its own qualification stop.
