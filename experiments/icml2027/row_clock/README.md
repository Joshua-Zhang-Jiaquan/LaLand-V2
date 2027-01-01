# Reuse clock inputs and Gaussian seeds within one row

This optional adapter targets the small tensors constructed from Python values in
[Cell.forward and row_seeds](../architecture/refinement.py). Each segment visits
the same [state reader](../state_loop/model.py) once in forward and once during
checkpoint replay. A D student uses one integer seed per logical row. The offsets
of its Gaussian counters still change by segment. P students use no noise.

Enter on the unwrapped student inside the existing serial row and synchronization
policy. Keep [state_device](../state_device/README.md) settings, inputs, teacher,
autocast and optimizer unchanged.

```python
with state_device.row_scope(net) as head, row_clock.reuse(net, enabled=True) as counts:
    with torch.autocast(net._candidate.device.type, dtype=torch.bfloat16, cache_enabled=False):
        out = net(*rows, teacher=target, seeds=seeds,
                  segment=net._candidate.segment, group=net._candidate.group)
        loss, stats = objective.combine(out, linked, batch, cfg, world)
    loss.backward()
```

Use `enabled=False` for a fresh-construction control. Use plain
`state_device.row_scope(net)` for the unchanged baseline. The shorter
`row_clock.row_scope(net)` wraps both contexts and yields the original head
counters. Nothing is installed in any worker.

On first use the adapter saves each distinct FP32 sine/cosine pair and, for D,
one int64 seed on the selected device. The largest payload is 24 bytes per row,
excluding allocator rounding and metadata. Every use still computes the learned
clock projection, preserving its gradient path. The original Gaussian function
recomputes all noise from the original absolute counters. Private method bindings
are removed on scope exit. Use one exclusive forward and complete first-order
backward per scope, with no input or weight mutation, modifying hooks, concurrent
forwards or retained graphs. Discard failed updates.

## Predicted constructor calls per rank at 131,072

Two serial rows × 32 segments × two visits gives 128 visits per rank per update.
The table counts only the targeted constructors. Each entry lists clock and seed
calls, respectively.

| Student | Fresh | Cached |
|---|---:|---:|
| P1 | 128 + 0 | 2 + 0 |
| P2 | 256 + 0 | 4 + 0 |
| D1 | 128 + 128 | 2 + 2 |
| D2 | 256 + 128 | 4 + 2 |

These logical counts cannot establish a blocking transfer, kernel time or speedup.
Guards and Python dispatch can add overhead. Qualification needs traces of actual
copies and waits plus synchronized full updates including teacher, optimizer and
all ranks. Check numerical replay, memory and timing against the unchanged
baseline as well as the instrumented control. No device measurements are included.

## Generated checks

From `experiments/icml2027` with the research dependencies available, run

```sh
python -BS -m unittest discover -s row_clock/tests -p test_source.py -v
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../..:${PYTHONPATH:-}"
python -B -m unittest discover -s row_clock/tests -v
```

The source check compares the cell body with the original after the one expression
substitution. The single-process CPU suite compares all three paths for each arm
using the [generated fixture](../state_joint/audit.py), three ordinary rows and one
linked row per update. It restores after the first update, adds a partial final
segment and checks clipping, gradients, AdamW, live projection inputs and Gaussian
calls. Teacher targets are supplied by the fixture. No full-size model, distributed
reduction or training release is needed.

## Local replay on January 1

All four CPU checks passed in the single-thread, generated-data environment. The baseline, fresh construction control and reuse variant agreed byte for byte on the recorded outputs, gradients, clipped updates and optimizer state for P1, P2, D1 and D2 through a restart. The tests cover generated tiny models at 256 and 288 positions. The 131K counts above are projections from the schedule. This test gives no H100 speed, memory or convergence measurement.
