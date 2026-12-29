# Training cost and memory estimates

Start the 200M research comparison on **one eight-H100 node** with packed
policy `[12, 1024, 65]`. Each rank processes three plain and one linked
16,384-position row. Compare the evidence-supervised H/L model, its optional
copy head and the collapsed single stack under the same sampling order and
execution policy. These estimates support qualification only. No new GPU
results or model-quality claims are implied.

## Reproduce offline

The only measurement inputs are the public [pilot calibration](../../../results/hl-block200/calibration-923.json)
and [telemetry](../../../results/hl-block200/telemetry-2944.json). The single-case
probe and budget calculator need neither file. No tool reads a corpus, tokenizer,
checkpoint, scheduler or held-out set. From the repository root run the
following in the same PyTorch 2.8 environment as training.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q experiments/icml2027/costing/tests
python -m costing.probe evidence evidence-copy flat-copy --policy 12 1024 65
python -m costing.probe evidence-copy --size 1b
python -m costing.report > /tmp/laland-offline-estimates.json
python -m costing.budget --size 200m
python -m costing.budget --size 1b
python -m costing.budget --size 1b --packed 69500 --long-rates 36000 30000 24000 16000 --overhead 0.20
```

The [saved estimates](estimates.json) include all 17 cases and the PyTorch
build. The full grid takes several minutes on a single CPU. The small tests
compare both forward and complete matrix counts against PyTorch's independent
`FlopCounterMode` on real tiny BF16 tensors. The full-shape runs use
`FakeTensorMode` with fallback kernels disabled. They allocate metadata for
tensor shapes. They do not instantiate real model-sized activations.

## Packed qualification

Policy entries are the number of layers whose activations are kept, CE rows
per chunk, and the live allocation threshold in GiB for retaining additional
CE activations. The threshold is checked before each chunk. H/L uses the
first entry for encoder layers. A flat model applies it to the former
encoder layers at the front of its decoder. Use the indicated values
explicitly in each new qualification recipe.

| 200M arm | Policy | GiB before CE | Sampled peak GiB | Matrix TFLOP per rank and update |
|---|---|---:|---:|---:|
| Legacy pilot | 12, 1536, 64 | 56.10 | 69.36 | 77.37 |
| H/L, evidence | 12, 1024, 65 | 56.24 | 68.20 | 77.23 |
| H/L, evidence and copy | 12, 1024, 65 | 56.27 | 68.38 | 77.25 |
| Single stack, evidence and copy | 12, 1024, 65 | 57.43 | 67.65 | 77.91 |
| H/L, AR and copy | 12, 1024, 65 | 56.36 | 68.47 | 86.64 |
| Single stack, AR and copy | 12, 1024, 65 | 57.52 | 67.74 | 87.30 |
| Gated indexed H/L, two deterministic rounds and copy | 12, 1024, 65 | 59.23 | 68.48 | 77.99 |
| Dense | 12, 1024, 65 | 33.45 | 67.98 | 238.30 |
| Sliding window | 6, 1024, 65 | 52.27 | 68.52 | 107.49 |
| Linear | 10, 1024, 65 | 36.91 | 68.34 | 85.23 |
| Sparse | 10, 1024, 65 | 31.39 | 67.61 | 83.66 |
| Hybrid | 8, 1024, 65 | 41.68 | 67.48 | 87.64 |

The pilot averaged 73.87 GiB on a 79.65 GiB board. Across three 200M pilot
policies, the observed peak board allocation exceeded the sampled tensor
estimate by 4.47 to 5.14 GiB. Applying that empirical offset to H/L with copy
suggests 72.85 to 73.52 GiB. The three calibration cases do not establish a
prediction interval. A different kernel, allocator, node or model can move
outside this range.

For **1B**, begin with `[1, 1024, 60]`. This gives 41.80 GiB before CE and
63.12 GiB at the modeled peak. Compare `[2, 1024, 62]` after a clean replay.
Its sampled peak is 64.40 GiB. The old 200M policy would already consume
139.13 GiB before the first CE check at 1B. Never reuse it for transfer.
Dense attention also needs specific kernel checks. At 524,288 positions one
full BF16 K/V cache per row costs 7 GiB at 200M and 18 GiB at 1B.
Across the four long stages, visible attention alone costs 141.23 exaFLOP
for the 200M dense fused forward and backward convention. Three additional
forward traversals would raise that term to 262.29 exaFLOP.

### Method and limitations

* Packed diffusion assumes mask density 5/8 and 64 linked answer tokens,
  giving 30,784 scored targets per rank. AR scores 49,216. Random masks,
  linked lengths and memory fragmentation change the real chunk boundaries.
* The probe follows the actual checkpoint and model graphs. Each CPU
  retention decision observes a simulated live allocation in place of the
  CUDA check. Count multiply-add as two matrix FLOPs, including observed
  checkpoint replay. Elementwise math, optimizer kernels, host work, DDP
  and data movement require the production trace.
* The memory estimate includes distinct parameter storage, two FP32 Adam
  moments, one FP32 gradient bucket, and live tensor storage of at least
  128 KiB. It samples every 40 operations, on outputs of at least 64 MiB
  and at CE decisions. It can miss peaks. CUDA workspaces, external usage,
  allocator rounding and trainer-side inputs are outside this estimate.
* Dense uses a synthetic fused GQA operator with a right-aligned triangle,
  Q/K/V, output and FP32 log-sum-exp. The sliding-window estimate makes
  all tiled FP32 rectangles and expanded GQA explicit in one synthetic
  batch. The actual implementation bounds workspace by grouping tiles.
  Neither proxy can certify GPU kernel eligibility or memory use.

## Stage budgets

Each run gets eight H100s. The project cap counts all outstanding
commitments. The 200M confirmation phase assigns 2,400 H100-hours across
six runs. Transfer assigns 1,600 across two 1B runs. Reserve 20% of billed
time in this example for validation, saving, restart and other overhead.
This leaves 40 and 80 update hours per run respectively.

The historical 200M packed and streamed observations were both at 16K.
Applying 417,530 packed positions/s and 78,270 streamed positions/s
throughout would cost 177.1 H100-hours per 10B run before overhead.
The transfer scenario scales both rates by the rounded ratio
`464.11 / 77.25` of 1B and 200M projected matrix work per rank. At unchanged
matrix throughput this implies 69,497 packed and 13,028 streamed positions/s.
The projected update cost of 1,064 H100-hours per transfer run already
exceeds the 800-hour total allowance. Recompute with measured rates before
approving transfer. No long-stage throughput was measured by this package.

For these packed-rate assumptions the remaining 5,368,709,120 positions
require effective aggregate rates of **40,394 positions/s at 200M** and
**24,253 positions/s at 1B**. The common-rate allocation below divides
remaining time in proportion to positions. Faster stages can offset slower
ones. Use the sum of stage durations to check the full budget.

| Width | Updates | 200M hours | 200M seconds/update | 1B hours | 1B seconds/update |
|---:|---:|---:|---:|---:|---:|
| 65,536 | 2,048 | 14.77 | 25.96 | 24.60 | 43.23 |
| 131,072 | 512 | 7.38 | 51.92 | 12.30 | 86.47 |
| 262,144 | 256 | 7.38 | 103.83 | 12.30 | 172.94 |
| 524,288 | 128 | 7.38 | 207.67 | 12.30 | 345.87 |

## GPU validation procedure

1. Use the controller's verified release and one eligible eight-card
   allocation. Keep all running and queued commitments within 32 H100s.
   Use separate run IDs for distinct execution policies.
2. At each length verify the first saved update and replay the second from
   that checkpoint. Require finite objectives, agreement of losses and
   sampled optimizer state, and valid checkpoint digests. Keep both
   attempts in the cost ledger.
3. Exclude 20 warm-up updates, then compare 100 synchronized updates using
   the production `profile-<width>.json` and `cost-profile-<width>.json`.
   Require peak board fraction below 0.968 for selection. The emergency
   stop at 0.99 is a separate limit. A completed profile file alone cannot
   establish safe promotion.
4. Among policies within 6% of the fastest safe throughput, prefer mean
   board use and mean NVML busy time both above 90%. Busy time counts
   active kernels. Consult executed matrix work, timing and rank balance
   separately. Treat missing telemetry as unavailable. For 200M H/L only,
   if memory is low with healthy throughput, profile `[12, 1024, 66]`
   separately. Back off to `[12, 1024, 60]` under pressure. Reduce retained
   layers first when pressure precedes CE.
5. For dense cached attention, confirm that the rectangular path uses
   an eligible fused kernel. A materialized 4,096 by 524,288 Boolean mask
   alone would consume 2 GiB. Check backward peak as well as inference.
6. Compare live causal NLL, masked CE where applicable and linked
   answer recovery on the prescribed development split. For a copy model
   use the matching frozen evaluator with `--language --oracle --head-off`
   for a paired fixed-route ablation. Training evaluates the live head.
   Preserve the [scientific gates](../../../PLAN.md) at every boundary.
   The standalone 524K test and locked panels remain out of scope.

## Streamed execution alternatives

The [18 synthetic stream traces](streaming.jsonl) compare one plain row
of the H/L evidence-copy model. Reproduce them with the same CPU environment.

```bash
python -m costing.streaming > /tmp/laland-streaming.jsonl
python -m costing.streaming --mode whole --size 1b
python -m costing.budget --size 1b --long-rates 60000 18000 18000 18000
```

Each row in the table uses one or two pieces with a single outer group.
The matrix column is logical GFLOP per plain input position, including
the backward pass. The memory column reports sampled peak GiB for that
specific fixture. It excludes earlier context beyond the indicated pieces.

| Layout | 200M pieces | GFLOP | GiB | 1B pieces | GFLOP | GiB |
|---|---:|---:|---:|---:|---:|---:|
| Original nested replay, 256 CE rows | 1 × 16K | 1.728 | 5.62 | 1 × 16K | 9.320 | 22.07 |
| Original replay, 1,024 CE rows | 1 × 16K | 1.728 | 7.65 | 1 × 16K | 9.320 | 22.85 |
| Checkpoint only each segment | 2 × 16K | 1.442 | 44.66 | 2 × 4K | 7.830 | 46.20 |
| Whole row, selective retention | 1 × 64K | 1.258 | 68.44 | 1 × 64K | 7.245 | 63.24 |

At 64K, a single row has as many input positions as four 16K rows.
Keeping selected layer and CE activations avoids replay of the entire row.
For subsequent widths, one checkpoint per segment reconstructs that
segment once with its internal checkpoints disabled. In that case the
number of saved tensors must be independent of allocator pressure.
The 1B two-piece 8K alternative already reached 69.77 GiB before allocator
and larger-prefix costs. Prefer 4K pieces at 1B until the long-stage
profile demonstrates headroom.

Increasing the CE chunk from 256 to 1,024 reduces projection launches
fourfold on the plain 16K fixture and leaves the matrix count unchanged.
For four 4K pieces, an extra replay group increased work by about 10%.
These are reasons to measure the new layouts. Actual speed depends on
kernel efficiency, the full carry, vocabulary casts and rank imbalance.
The tiny CPU controls compare all four objective outputs and gradients at
fixed chunk size. Altering chunk size separately changes floating-point
reduction order and needs its own replay check.

If transfer sustained 69,497 positions/s at 16K and 60,000 at 64K, the
remaining 131K–524K stages would need an effective 17,359 positions/s.
At 18,000 positions/s over those lengths the pair would consume about
1,563 H100-hours including the illustrative 20% overhead. This small
margin makes measured qualification necessary.
