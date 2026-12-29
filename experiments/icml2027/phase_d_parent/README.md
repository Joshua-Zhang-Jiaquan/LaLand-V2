# Phase D parent admission and cost replay

This offline package proposes an operator-reviewed lock for **six fresh 200M runs**. A proposal can be constructed only after a registered finalist decision identifies a candidate and control. The package cannot submit or restart work, install a lock, acquire a GPU, load a corpus or open a confirmation panel. The examples in [tests/fakes.py](tests/fakes.py) use fabricated commitments and scores. They have no launch authority.

## What changes at the training boundary

| Field | Campaign generator | Parent admission |
|---|---|---|
| IDs | `c<LABEL>-s<SEED>` | Same IDs for 42, 43, 44 on each side |
| Requested updates | 11,778 | 8,834, including the final 15,936 × 16 alignment batch |
| Completed positions | 10,000,000,000 | 4,631,290,880 |
| Checkpoint hours | 1.0 | 1.0 plus the registered trainer-hour target, deduplicated |
| Protected steps | 128, 512 | Same |
| Runtime ceiling | 2,880 minutes | Prospective per-role value from 15 to 2,880 minutes |

Both roles start from scratch. Their optimizer horizon, data, corruption seed rule, objective, precision, model and packing policy stay fixed. Each seed's prospective order commitment is the canonical digest of `[INVENTORY, stages.schedule_id(), seed]`. Both sides use the same physical bundles and per-row seeds. Selection and confirmation have separate order commitments because the former ends at update 2,048. The trained variant uses `finalist_dev.reports.variant(recipe.fixed())`.

The parent worker remains the 16K implementation in `a6a18054ff59`. Its original sample replay and 20+100 profile run during the fresh job. Teacher-bearing jobs retain the device-placement wrapper in `ops.latent_train`. The controller permits a clean pause to resume on the exact same commit and fixed configuration. This package only approves the exact registered 8,834-step spec. An approved parent cannot continue to 65K through this lock. A successful development gate makes the checkpoint eligible for the separate [65K plan](../long_training/README.md), which requires a new approval and output.

## Required case-free packet

Use the review checkout with the frozen Python dependencies, `ops/worker.sh` and this package. Set `PYTHONPATH` to the release's `experiments/icml2027`, `experiments/hl-block200` and repository root. Digests use the canonical JSON convention from `evaluation.long_context.digest`. File hashes, checkpoint hashes and the operations release hash use the actual file bytes.

| Field | Commitment |
|---|---|
| `protocol` | `phase-d-parents-v1` |
| `intent` | Independently registered `confirmation.contract.verify_intent` public fields for 200M confirmation. Omit all four private pins. Include the actual generated IDs, order identifiers, model source, count, rounds, decoder, region metric, timing target and tolerance. |
| `nominees` | The complete `packet` from the independently verified `finalist_dev.bridge.review` result. Include all six legacy objectives and all 32 campaign slots, retaining explicit held and failed outcomes. The finalist ranking and selected variants are recomputed. |
| `objectives`, `anchor` | Exact JSON objects from `results/icml2027/objective/objectives.json` and `results/icml2027/screens/anchor.json` in the approved source. The 5% normalized objective and lexical anchor remain fixed. |
| `releases` | Mapping of all 111 bundle names to the approved release-file digests. The inventory and ordered finalist prefix are independently checked. |
| `operations` | `commit`, `manifest` containing the exact text of the frozen launch release's files.sha256, `release_sha256`, `minutes` keyed by candidate and control, and a positive aggregate `later_gpu_hours` reserve for the later training stages. |

The reviewer checks 98 frozen dependency files against the launch manifest. Each pair must use a common release, including when a research model competes against a separate control implementation. The two implementation source IDs may differ. External review must also confirm the commit's provenance, the full release and the exclusion audit. The packet digest alone cannot establish that an operator collected or independently witnessed genuine evidence.

## External review sequence

Use a new proposal file outside the operational locks directory. The first command writes only that proposed file. No other subcommand writes.

```sh
python -m phase_d_parent prepare --packet "$PACKET" --registered "$INTENT" \
  --expected "$PACKET_SHA" --out "$PROPOSAL"

python -m phase_d_parent verify --packet "$PACKET" --registered "$INTENT" \
  --expected "$PACKET_SHA" --lock "$PROPOSAL" --approved "$REVIEWED_SHA"
```

The six training specs occupy the controller's `approved` list under one `commit`. The existing controller checks membership and commit but does not replay this registration. Separate operator lock installation, independent review, the live account check, external hold and data checks all remain necessary. There is no standing authorization for a launch or later phase.

For other checks, retain the five input arguments of `verify` and change the subcommand.

* `admission --parent16 ROOT --witness JSON --observation SHA` checks an externally authenticated, time-specific account record. It contains `lock` (reviewed digest), exact `spec`, `account` with committed cards, charged and reserved hours by phase and attempt states, `confirmation_attempts`, and `checkpoint` (null on the first attempt). Each previous confirmation attempt supplies `id`, one-based `index`, `spec`, `commit`, `release` and `status`. Prior attempts remain charged. The check reserves the proposed attempt, all unstarted parents and later-stage allowance inside both the 2,400-hour phase cap and the 7,500-hour program cap. It cannot refresh the snapshot or guarantee capacity.
* `parent --parent16 ROOT --id RUN --checkpoint-sha256 PIN` inspects one clean output at `ROOT/RUN`. It verifies a memory-mapped AdamW snapshot, inventory frontier, training and billing prefixes, restore events, replay and measured profile, protected files, 16K development and terminal state as applicable. Keep the parent immutable after handoff. A failed boundary remains held.
* `crossing --parent16 ROOT [--parent65 ROOT] [--staged ROOT] --witness JSON --observation SHA` reconstructs the native `training.audit.match` output when the owning checkpoint and terminal snapshot reside in different directories. Within each supplied root, the directory name must equal the original run ID. The witness contains `lock`, `seed` and `arms` keyed by candidate and control. Each arm supplies `step`, the independently authenticated terminal `sha256`, `crossing_sha256`, and its `release` map with parent16, parent65 and staged digests as applicable. Validate the preceding boundary receipts and approvals before freezing these witness hashes. This adapter authenticates the two snapshots and recorded crossing. It cannot independently reconstruct unobserved scheduling decisions.

## Accounting and limitations

* The comparison uses the trainer's recorded `cost_steps` crossing. This decision precedes development, while recorded hours include that work. A post-update log may reach the target one update before the pinned checkpoint. The reader never interpolates a crossing, replaces it with a better-scoring checkpoint or adjusts the target for the teacher. Missing pins stop verification.
* The matched checkpoints must have the same seed, stage, world size, screen and **release digest at the crossing**. A later release may legitimately differ from the one owning that earlier checkpoint. A measurable overshoot remains in the report, including an explicit failure beyond the registered tolerance. Context exposure, pairwise tolerance and selection still require the independent confirmation review.
* The trainer clock includes teacher forward work. The separately trained teacher's historical preparation time is checked against both finalist measurements and deduplicated by digest in `teacher_preparation`. It is already present in the upstream development and campaign accounts. Do not add it again to trainer hours, multiply it by the number of seeds or deduct it from the matched target. The separate 131K preflight stays in the resource accounting of [later training](../staged_training/README.md).
* The reviewer uses compact authenticated development records and synthetic CPU regression tests. No production fit, timing, promotion or model superiority follows from these checks.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= \
python -m pytest --import-mode=importlib -q experiments/icml2027/phase_d_parent/tests
```
