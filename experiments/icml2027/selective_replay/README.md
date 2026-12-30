# Retain layer activations or vocabulary activations?

[Registered comparison](DESIGN.md) · [Raw measurements](evidence.json) · [Differences from row casting](frontier.json) · [Independent audit](review.py)

**Test layer retention when a segment fits comfortably.** For the 1B model shapes, keeping the layer activations removed 13.56% to 14.49% of counted matrix work and added about 19 GiB to the sampled tensor peak. Keeping both layers and output projections removed about 16%. The lower-storage option for the masked decoder was keeping the output projections alone. That cut 1.39% with the same sampled peak as reusing a vocabulary cast.

All 22 CPU checks passed. These are CPU operation counts and live tensor estimates for a single 4,096-position segment. Leave the training configuration unchanged until a full row, all ranks and a hardware restart have been measured. Lower operation counts do not guarantee shorter steps.

## One fresh segment, 1,013,403,681 parameters

Both templates use lexical page search, a 64-wide copy head and two local state updates. The masked decoder has 20 encoder and 16 denoising layers. The causal model has 36 causal layers. Each hidden size is 1,536 and each vocabulary projection uses a 512-wide input and 248,070 output IDs. The synthetic plain segment has 2,048 active targets for masked training or 4,096 for causal training. Each CE tile covers 256 targets. Counts include forward, replay and backward. One multiply and add count as two operations.

| Checkpoint treatment | Masked TFLOP | Change | Peak GiB | Causal TFLOP | Change | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| Native | 37.600 | 0 | 19.82 | 40.311 | 0 | 20.35 |
| Cast once per row | 37.600 | Reference | 20.05 | 40.311 | Reference | 20.59 |
| First two CE tiles | 37.469 | −0.35% | 20.05 | 40.180 | −0.32% | 20.59 |
| First layer | 37.449 | −0.40% | 20.21 | 40.159 | −0.38% | 20.77 |
| First layer and two CE tiles | 37.319 | −0.75% | 20.25 | 40.028 | −0.70% | 20.80 |
| All CE tiles | 37.077 | −1.39% | 20.05 | 39.264 | −2.60% | 21.57 |
| All layers | 32.153 | −14.49% | 39.43 | 34.845 | −13.56% | 39.68 |
| All layers and CE tiles | 31.630 | −15.88% | 40.85 | 33.798 | −16.16% | 42.99 |

Each treatment after the reference also reuses the row cast. Native executed 24 full BF16 table casts for masked training and 48 for causal training. Every other schedule executed one. A cast is absent from the counted matrix work. The extra BF16 table alone occupies 0.237 GiB. A fresh differentiable view connects each use to the master weight.

Consider total matrix work and sampled peak bytes together, using unrounded measurements. Among the cast-reuse schedules, the three all-CE or all-layer treatments are the only undominated choices for masked training. For causal training, every treatment after the reference remains undominated. In particular, holding its first two CE tiles keeps the same sampled peak. Holding all of them adds 0.976 GiB. This is a within-shape comparison.

The [shape tracer](meta.py) uses PyTorch FakeTensorMode with fallback kernels disabled. It keeps lexical postings, reranking and ID gathers, substituting only the truth values of the two lexical alignment and clean-ID predicates and the declared active CE count for `nonzero`. It tracks distinct backing stores of 128 KiB or more after initialization and samples at large allocations, every 40 dispatches and after forward. It includes the FP32 model, one gradient bucket and two AdamW moments. The frozen lexical projections account for 393,216 parameters. Causal training additionally freezes 6,144 timestep parameters. The storage estimate excludes allocator overhead, sharding and communication workspaces, preceding prefix states and later segments. The group contains up to 16 segments. A single segment never activates the outer group checkpoint.

## Numerical checks

[Real BF16 computation](numerical.py) uses 16 generated rows of 256 positions. Each row has four 64-position segments, an uneven 13-target CE tile and no autocast cache. The two group sizes exercise both sides of the outer checkpoint condition. A fixed reduction combines eight simulated ranks. All 32 comparisons against the native schedule, including four native repeats, agreed exactly on page IDs, supervised scores, sufficient statistics, local and reduced gradients, clipping, parameters and optimizer moments. Each of the 20 independently invoked settings produced identical output on a complete second pass.

The [audit](review.py) recounts the avoided products from the layer dimensions and active target counts. In the tiny model, the first two CE tiles cover 1,233 of 1,942 masked targets and 1,280 of 3,104 causal targets. Checkpoint replay stops before the final feed-forward down projection. The layer savings therefore exclude that product. The [independent native check](tests/test_native.py) runs the original module without dispatch counting on one plain and one linked row for each decoder and group size.

## Reproduction

Run from the repository root with the versions in [the source record](evidence.json). The measurements use PyTorch 2.8.0a0, NumPy 1.26.4 and Python 3.12.3. Set `OUT` to a fresh directory on a CPU machine. No corpus, credentials, checkpoints or accelerator are needed.

```bash
set -eu
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
base=experiments/icml2027/selective_replay
pin=48b9772f14c55fa74b74ba290b983cc987ab5ac03a6b8762493acf3a0b52ad9b
test "$(python -m selective_replay.worker --identity)" = "$pin"
python -m pytest -q --import-mode=importlib -p no:cacheprovider "$base/tests"
for copy in a b
do
    mkdir "$OUT/$copy"
    for i in $(seq 0 19)
    do
        python -m selective_replay.worker --expected "$pin" --setting "$i" > "$OUT/$copy/$i.json"
    done
done
python -B -S -m selective_replay.review --pair "$OUT/a" "$OUT/b" | cmp - "$base/evidence.json"
python -B -S -m selective_replay.review | cmp - "$base/frontier.json"
```

Keep the segment size and CE order fixed for the first hardware comparison. Test the inexpensive CE treatments and the combined treatment that avoided the most matrix work against native and cast-only. Require measured whole-row peak memory, synchronization, checkpoint replay and training equivalence before selecting a schedule. There is no change to the screen roster or permission to begin transfer.
