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
