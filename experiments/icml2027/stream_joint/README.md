# Streamed target selection and one causal layout per segment

This optional comparison combines [CPU target offsets](../target_offsets/README.md) and the [decoder layout](../decoder_layout/README.md) in a separate reader. It keeps the original training program, deployment and checkpoint writers untouched. No scheduler interface is included.

## Interface

Use the paired adapter and factory on one assigned streamed AR row. The input recipe must describe the same segment width as the forward call.

```python
import torch
from stream_joint import inputs
from stream_joint.model import make, row_scope
from training.objective import combine

net = make(arm, mode="native", size="tiny", ce_chunk=13).train()
rows, linked, seeds = inputs(bundle, 0, [member], step, device, recipe)
segment, group = recipe.stream.get(str(batch.width), [4096, 16])
with row_scope(net):
    with torch.autocast(device.type, dtype=torch.bfloat16, cache_enabled=False):
        output = net(*rows, segment=segment, group=group, seeds=seeds)
        loss, statistics = combine(output, linked, batch, recipe, 1)
    loss.backward()
```

Compare with `stream_c4.make` and `training.objective.inputs` using the same configuration and weights. The four supported modes are `native`, `cast`, `retain` and `both`. For unmodified evaluation use ordinary input tensors. For a checkpointed streamed training row the combined reader rejects missing precomputed offsets. A new `200m` comparison would keep the default CE tile and require separate authorization and qualification.

The [factory](model.py) uses the existing target adapter's initializer and replaces only its class map on a private copy. The segment guard runs before any inner retention changes. The indexed reader consumes the selected integer views, then calls the original aligned decoder with the shared layout inserted below its copy channels. The outer checkpoint code, two-level sums, layer order, residual update and vocabulary lease remain unchanged.

## Synthetic measurement

The [CPU audit](audit.py) creates two four-row batches with three ordinary rows and one linked row containing 11 active targets each. It uses the original bundle conversion on generated arrays, BF16 autocast, the native per-component denominators, one backward per row, clipping and unfused AdamW. The first update uses width 64. After an in-memory strict checkpoint restore, width 160 triggers a second checkpoint group and a partial final segment. A 13-target CE tile exercises empty and uneven chunks.

Each pair must match byte for byte in inputs, linked flags, seeds, losses, statistics, every gradient before and after clipping, updated weights, AdamW counters and moments. The audit checks parameter and optimizer registration order, the original forward function, chronological segment visits, CE tile sequence and all target views during replay. It counts actual ATen calls in the model and backward, outside input planning and independent target verification. The CPU dispatcher excludes only construction of the tiny local mixer's causal bias descriptor using [the instance-scoped measurement helper](../stream_outer/audit.py).

These are single-process comparisons. They do not measure CUDA launches, speed, memory capacity, collective behavior or quality. The simultaneous treatment cannot assign any timing change to one component.

## Observed calls

All eight pairs in the [CPU report](calls.json) matched through the restart and 16 paired optimizer updates. In each pair, the control used 16 target `nonzero` calls in forward and 20 in backward. The combined implementation used zero, consuming 36 index views and building 36 layouts over the same 36 segment entries. Each pair retained 58 CE calls in forward and either 132 in backward with native checkpoints or 74 with cast reuse and retention.

The counts below cover both steps for one reader. Within each family, the one-read and two-read variants had the same counts. The replay column counts negative-infinity score fills during backward. The derivative column separately counts zero fills applied to the gradient.

| Tiny reader and mode | Forward score fills | Replay score fills | Derivative fills |
|---|---:|---:|---:|
| F1 or F2, native | 128 → 64 | 288 → 144 | 128 → 64 |
| F1 or F2, both | 128 → 64 | 160 → 80 | 128 → 64 |
| H1 or H2, native | 64 → 32 | 144 → 72 | 64 → 32 |
| H1 or H2, both | 64 → 32 | 80 → 40 | 64 → 32 |

The separate uninstrumented sparse-row test also matched outputs and gradients for F2 in all four modes. Fewer observed operations do not establish an accelerator speedup.

## Reproduction

From `experiments/icml2027` run the following commands. The first runs the full paired numerical comparison. The second checks the recorded call counts, mutation controls, scope guards, registration order and uninstrumented sparse-row gradients.

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MALLOC_ARENA_MAX=1
python -B -m stream_joint.audit | cmp - stream_joint/calls.json
python -B -m unittest discover -s stream_joint/tests -v
```
