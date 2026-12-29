# Reuse one BF16 vocabulary conversion across a streamed row

The long-context trainer disables the automatic cast cache and [passes no packed policy](../training/train.py) on streamed rows. In the [research model](../architecture/network.py) and [single-pass controls](../controls/network.py), that causes every cross-entropy tile to convert the active part of the same FP32 table to BF16 again. Recomputing nested checkpoints repeats those conversions.

**CPU result.** On 16 small synthetic training rows, the original path made 614 conversions of the tied vocabulary. The candidate made 16. The two implementations gave bitwise-identical outputs, gradients after each row, clipping norms, clipped gradients, updated parameters and AdamW states. This is an operator count. The effect on update time, actual memory traffic, allocator peaks and H100 utilization remains unknown. No released model, optimizer, training worker or scheduler configuration changed.

## How it works

The [candidate](candidate.py) inherits the research and conventional models. On the first streamed projection it casts a detached slice of the table under BF16 autocast and retains the result until backward ends. Each subsequent projection takes a **fresh FP32 slice of the master** and uses the [original cast view](../architecture/vocabulary.py). Its backward sends each projection gradient to FP32 before the next accumulation. Sharing a differentiable BF16 tensor across tiles would instead accumulate gradients in BF16.

The opt-in `one_row()` scope covers exactly one checkpointed row and its entire backward pass inside DDP's accumulation policy. It checks the identity, storage, version, shape, stride, dtype and device of the master. It blocks evaluation, a packed policy inside the scope, missing backward, multiple forwards, nested use and an enabled automatic cast cache. Temporary hooks check that the streamed CE participated in backward, the checkpoint replay ran and the FP32 master received a gradient. On every exit the scope releases its payload and removes both hooks. The scope adds no parameters, buffers or optimizer fields. Use a new scope for every row even when accumulating gradients. Existing packed calls use the inherited packed implementation outside the scope.

## What was measured

The [single-process check](evidence/single.json) runs two updates per architecture. Each accumulates an ordinary row and a linked row with two empty segments. Rows contain 256 generated positions in four cuts of 64 positions grouped two at a time. A 13-row cross-entropy tile forces uneven tails. The tiny table has 96 active IDs and embedding width 16. The operator counter filters conversions by the full slice's shape, source address and dtypes. Backward counts include recomputation of the grouped, segmented and tiled checkpoints.

| CPU model | Gradient tensors | Original forward casts | Original backward casts | Candidate forward casts | Candidate backward casts |
|---|---:|---:|---:|---:|---:|
| Lexical lookup with copy head | 46 | 40 | 99 | 4 | 0 |
| Two tied refinements with indexed routing | 56 | 40 | 99 | 4 | 0 |
| Flat causal model with copy head | 45 | 48 | 120 | 4 | 0 |
| Single-pass window control | 27 | 48 | 120 | 4 | 0 |

The [two-rank Gloo check](evidence/gloo.json) repeats the four comparisons with independent rows per rank, a 64 MiB DDP bucket limit, gradient views and the trainer's AdamW grouping. In each of two updates, gradients differed across ranks on the first accumulation with `no_sync()` and matched after the second. Both ranks had identical updated parameters. At each stage the reference and candidate matched byte for byte. Separate fresh invocations reproduced both the single-process and distributed reports.

The sparse targets in this isolated check include offsets 135 and 234, and the loss uses two synthetic microbatches per rank. A separate [trainer rehearsal](../stream_update/README.md) uses generated linked spans, four microbatches per rank, the native global objective and an additional latent model. The two measurements answer different questions.

## What could change at scale

For segment `i` with `a_i` positive-weight targets, the original forward calls the head `max(1, ceil(a_i / 256))` times. The [shape calculation](traffic.json) counts only nonempty calls when estimating conversion volume, excludes checkpoint replay and assumes 4,096 positions per cut. Each avoided conversion accounts for four bytes read and two bytes written per element, before caching, fusion or reuse on hardware. The table has 248,070 active rows.

| Full 524K plain row | Additional retained BF16 payload | Nonempty forward calls | Logical conversion traffic avoided |
|---|---:|---:|---:|
| 200M, 2,560 selected targets per cut | 121.13 MiB | 1,280 | 453.87 GiB |
| 200M, causal | 121.13 MiB | 2,048 | 726.41 GiB |
| 1B, 2,560 selected targets per cut | 242.26 MiB | 1,280 | 907.75 GiB |
| 1B, causal | 242.26 MiB | 2,048 | 1,452.83 GiB |

The fixed 2,560 case illustrates a 5/8 mask fraction. Actual corruption varies across blocks. Across the four registered long stages, one arm has 47,104 rows including 35,328 ordinary rows. Under the fixed mask illustration, ordinary forward conversions fall from 9,830,400 to 35,328. For the larger model that is 6.63 PiB of logical conversion volume. The computation still pays for vocabulary matrix multiplication, softmax, backward conversions, all model layers and communication. A wall-time projection based solely on these byte counts would be unreliable.

## Reproduction and next gate

From the repository root in the pinned CPU environment, use a fresh file for `GLOO_OUT`. The distributed test launches two local CPU processes on loopback. These commands use no private corpus or accelerator.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P=experiments/icml2027/stream_cast
python -m stream_cast.replay | cmp - "$P/evidence/single.json"
python -m stream_cast.traffic | cmp - "$P/traffic.json"
python -m stream_cast.distributed --out "$GLOO_OUT"
cmp "$GLOO_OUT" "$P/evidence/gloo.json"
python -m pytest --import-mode=importlib -q "$P/tests"
```

A separately reviewed disposable job must measure the streamed 16K calibration shape before considering longer stages. Compare identical source and optimizer states, masks, ranks, accumulated losses, gradients, clipping, AdamW updates and resume behavior. Profile synchronized full updates and memory, including the extra retained payload. Preserve the current evidence and cost rules. This CPU probe grants no hardware or release approval.
