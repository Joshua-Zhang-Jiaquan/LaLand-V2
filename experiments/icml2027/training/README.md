# Matched training

This worker runs one experiment on one 8-H100 node. Use a private output directory for each ID. Scheduling, admission and the aggregate 32-card cap stay with the controller. The worker never requests resources or reads final test sets.

From the repository root, set `DATA` to the private hl-block200 release directory with a sibling hl-round2 development panel. Use a snapshot of this source for each experiment family.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1
python -m pytest -q experiments/icml2027/training/tests
torchrun --standalone --nproc-per-node=8 -m training.train \
    --config "$CONFIG" --data "$DATA" --out "$PRIVATE_RUN"
```

Example JSON for an objective screen

```json
{
  "id": "obj-a1r1-s42",
  "model": "legacy_b",
  "seed": 42,
  "steps": 512,
  "answer_norm": true,
  "router_norm": true,
  "answer_weight": 0.01,
  "router_weight": 0.05,
  "policy": [12, 1536, 64]
}
```

## Objective comparison

Hold seed, data, update count and packed policy fixed. Cross both flags independently at answer weight 0.01. Include 0.05 and 0.10 with both flags enabled. Select using paired development evidence outside the trainer. The length-adjusted B model, AdamW, warmup and 10B-position learning-rate horizon match the pilot. Row noise uses `seed + 64 * step + global_row_index_in_step`.

Let P be the sum of importance-weighted plain losses divided by all plain positions, A the sum on annotated targets divided by all answer tokens, R the mean row router objective and N the sequence length. The loss is `(1 - a) P + a A / d_a + r R / d_r`, where a and r are the configured coefficients. Each d equals one when its flag is enabled or N when disabled. Both flags disabled preserve the pilot's relative task weights while rescaling the whole loss by 1/N. Global denominators include every rank. DDP averages gradients once per optimizer update. A rank can have zero linked examples during accumulation.

## Recovery and evidence

The run checks all 111 training release commitments, verifies each bundle's contents on first use and verifies the development data. Training uses the original packed four-row path through 16K and streamed checkpointing at longer lengths. Setting `policy` to null selects streaming throughout. The profile covers updates 21 through 120. Training throughput counts physical positions, excluding development and checkpoint I/O. The cost log includes development, checkpoints and replay within the trainer, up to its last persisted event. The scheduler ledger is authoritative for billed time.

A checkpoint round trip on steps 1 and 2 tests recovery. Each payload has an SHA-256 sidecar. The latest pointer commits only after verification. Restart with the same release, output directory and recipe. Only `steps` may increase, through step 11778. A development gate failure leaves the experiment held. Touch `$PRIVATE_RUN/pause` for a checkpoint after the next update or set `STOP_EPOCH` in Unix seconds with sufficient time for I/O. Remove the pause flag before restarting.

Optional `pin_steps` and `pin_hours` arrays retain exact updates and the first update observed crossing each trainer GPU-hour threshold. Keep the actual crossing times alongside scores when matching costs. A private `pins.json` list can also protect existing step numbers from pruning. The last two payloads, step 128, best development loss by stage, and stage ends are retained. Sidecars survive pruning. Private checkpoint payloads and per-example development logs stay outside Git.

## Research arms

Use `model` equal to `research` and mount the paired architecture and evaluation packages. The training path imports the development and linked-answer evaluators plus the historical links generator. Freeze each release before starting a matched family. The objective-only worker in commit `1dde7e1` has its own source digest and should be used when resuming those probes.

Example for a gated state loop with fresh initialization

```json
{
  "id": "loop-s42",
  "steps": 512,
  "seed": 42,
  "model": "research",
  "architecture": {
    "size": "200m",
    "adjusted": true,
    "memory": "gated",
    "retrieval": "indexed",
    "correction": "surviving",
    "supervision": "both",
    "refinement": "deterministic",
    "rounds": 2,
    "location": "local",
    "decoder": "diffusion",
    "hierarchy": true
  },
  "answer_weight": 0.01,
  "router_weight": 0.05,
  "state_weight": 0.01,
  "policy": null,
  "stream": {"16384": [4096, 16]},
  "pin_hours": [1.0],
  "pin_steps": [128, 512]
}
```

This example uses streaming pending hardware qualification. Packed training uses `[kept_encoder_layers, CE_chunk_size, logit_retention_GiB]` for 16K updates. The optional stream map selects a segment size in positions and segments per checkpoint group for each length. Unspecified lengths use 4096 positions and 16 segments. The archive stays on the device for training. The `1b` preset uses a peak learning rate of 0.0002. The trainer records both total and trainable parameter counts.

* Changing `decoder` to `ar` selects next-token prediction. Changing `hierarchy` to false removes the H/L split. Both choices are independent of state refinement.
* The `diffusion` refinement needs `--teacher PATH` and the matching `teacher_sha256` in the recipe. The teacher must have a matching private checkpoint receipt from this training release. Supply `architecture.teacher_dim` when widths differ. Only detached hidden targets reach the state auxiliary loss. Count the teacher's training cost separately from its forward passes in this run.
* The `evidence` and `both` supervision modes require the sha256-pinned training annotation file alongside the private tokenizer in the hl-next16 raw directory. The first bundle realigned answers by nine positions. Evidence offsets remain absolute. Only the current value is supervised on updates, both operand pages on arithmetic and both links on two-hop examples. The labels go to the router training loss only.
* Research runs rank checkpoints by the development causal suffix loss. Linked-answer diagnostics use learned retrieval on development documents. Per-row reports stay private. The worker stops at a failed language or retrieval gate and records the rejection. The controller retains responsibility for comparisons, broader scientific decisions and closed test access.

## Stage qualification

At each new length the worker restores the first committed update and runs the second update twice from the same state. It verifies loss components and gradient norm plus a deterministic sample of weights, first moments, second moments and counters for every trainable parameter. A relative tolerance of 0.002 and absolute tolerance of 0.00001 allow for GPU arithmetic. Only one update counts toward the position budget. Both attempts count toward wall cost.

The profile then uses the 100 updates after 20 warmups at that length. End-of-update board usage and NVML busy fractions are samples. They do not estimate tensor-core FLOP utilization. Missing NVML telemetry remains missing. Peak board usage combines the maximum reserved allocation with an estimate of external device memory. Execution profiles above the safety threshold are excluded. Among profiles within 6% of peak stable throughput, prefer a policy with both sampled averages above 90%. If none qualifies, report the fastest safe one.

## Read-only verification

```sh
python -m training.audit inventory --data "$DATA" --bindings screen
python -m training.audit profiles --width 16384 "$POLICY_ONE" "$POLICY_TWO"
python -m training.audit match --hours 1 --tolerance 0.02 "$CONTROL" "$CANDIDATE"
```

The inventory audit reads training metadata and checks annotation alignment. The example also verifies the first bundle’s token digest and reconstructs each annotated answer from the supervised pages. It checks span keys, two-hop bindings, latest values and both decoded arithmetic operands. All 16,384 screen queries passed, comprising 6,560 span, 4,096 two-hop, 2,448 updated and 3,280 arithmetic examples. This checks the labels independently of the model. Use `--bindings all` to repeat the semantic checks over all 10B training positions or `--payload` for all token digests alone. The committed inventory contains 329,776 rows, 10,000,000,000 positions, 5,171,874 annotated answer tokens and 1,912,704 supervised page references after excluding obsolete updates.

Profile comparisons require the same source, model, seed, optimizer recipe and data. Only the run ID and execution policy may differ. Cost comparisons check actual checkpoint digests, the same source, seed, stage and verified data at a predeclared crossing. The tolerance in the example is illustrative. Inspect actual positions and context exposure before declaring a comparison matched. The command reports any overshoot separately and never selects a winner from development or test scores.

### Training-only audit

The [aggregate audit](audits/nex-10b-bindings.json) covers all 111 training bundles and checks each payload digest. Of 1,319,104 verified answer blocks, 527,648 were span queries, 329,776 two-hop, 197,856 updates and 263,824 arithmetic. Every answer could be recovered from the pages targeted by the training annotations. This verifies the constructed supervision. Learned retrieval quality requires separate development evidence.

To reproduce the aggregate without reading held-out cases, run `python -m training.audit inventory --data "$DATA" --bindings all`. The check needs the training tokenizer and approximately 40 GB of sequential reads.
