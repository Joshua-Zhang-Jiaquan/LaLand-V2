# Reuse BF16 projection values within one training row

[Fixed comparison](DESIGN.md) · [Generated record](generated.json) · [Update check](audit.py) · [Traffic model](traffic.py)

The four fixed-condition students produced identical CPU results across two synthetic updates and a restart. Starting from [the device candidate](../state_device/README.md), cache the four BF16 weight values used by each causal decoder layer. Keep a fresh backward edge to the FP32 master for every use. The underlying trainable parameters and their object identities remain unchanged. This isolated adapter leaves all deployed workers unchanged.

## Measured on a tiny CPU fixture

Each update used three ordinary rows and one linked row with eleven labels. The second update restored both modes and added a partial final segment. The observer saw the following numbers of conversions from original decoder weight storage.

| Width | Control casts | Cached casts | FP32 backward casts | P1 and D1 matrix calls | P2 and D2 matrix calls |
|---:|---:|---:|---:|---:|---:|
| 256 | 512 | 64 | 256 | 4,159 | 4,655 |
| 288 | 640 | 64 | 320 | 5,198 | 5,818 |

Matrix counts include the observed `mm`, `addmm` and `bmm` calls in the instrumented row paths. They were unchanged within each comparison. The audit checked teacher inputs, objective components, scores, gradients, clipping, restored parameters and AdamW moments. The fixture supplies precomputed teacher targets. It does not measure a teacher forward, distributed performance or the cost of running a hardware experiment.

The test starts backward on a different CPU thread to exercise checkpoint recomputation. First forward requires the owner thread. Recompute requires an active gradient of the CE objective and an unconsumed vocabulary derivative. Both paths check object identity, versions and the selected device. Tests also cover altered weights, hooks added after entry, reentry, interrupting a backward, leaving a graph alive and sharing master storage. Only an exclusive row with a complete forward and backward is supported. The adapter cannot protect against untracked writes, global hooks or concurrent mutation.

## Calculated for the 200M configuration

The configured decoder has 112 eligible bias-free matrices with 134,676,480 elements. One BF16 value per element adds **256.875 MiB** of live payload per rank. The following estimates cover one serial two-row update per rank with 4,096 positions per segment. Assume two weight casts per segment in the control, one during forward and one during checkpoint replay. Backward still converts every weight derivative to FP32.

| Width | Segments per row | Original casts | Cached casts | FP32 derivatives | Omitted FP32 reads, GiB | Omitted BF16 writes, GiB |
|---:|---:|---:|---:|---:|---:|---:|
| 131,072 | 32 | 14,336 | 224 | 7,168 | 63.215 | 31.608 |
| 262,144 | 64 | 28,672 | 224 | 14,336 | 127.434 | 63.717 |
| 524,288 | 128 | 57,344 | 224 | 28,672 | 255.872 | 127.936 |

These are logical conversion volumes. Kernel fusion, cache hits, saved tensors, repeated guard checks and the framework allocator can alter actual traffic and peak memory. A speed or memory claim for H100 requires a paired hardware run including the teacher, synchronization and optimizer.

## Reproduce

From `experiments/icml2027`, use the existing training environment. The module has no training launcher. The tests only use generated tensors on CPU. In caller code, wrap each single active student forward and backward with `row_projection.row_scope(net)` at the location of `state_device.row_scope(net)`. End the context before the next row or optimizer step. Reusing a differentiable BF16 cast across multiple segments can accumulate in BF16 and lose gradient contributions.

```bash
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../..${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python -B -m unittest discover -s row_projection/tests -v
python -B -m row_projection.audit | cmp - row_projection/generated.json
python -BS row_projection/traffic.py
```

Two successful single-process runs matched the same record, SHA-256 `bd7307ce3bd25dd1ba15fd38753d6cc8e2f38de8169555a39ab2e396766fc321`. Earlier attempts that stopped under shared host memory pressure contributed no results.
