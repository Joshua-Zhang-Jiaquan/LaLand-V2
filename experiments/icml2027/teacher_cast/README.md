# Reuse frozen encoder weights within one training row

The [training target builder](../training/targets.py) calls
[extract_teacher](../architecture/network.py) under uncached BF16 autocast
on CUDA. Each 4,096-position cut visits the same frozen encoder. This optional
experiment converts its bias-free QKV, output, gate/up and down weights once
per row. It uses the original extraction loop and [Layer.forward](../../hl-block200/model.py)
on private views. Embedding, input projection, rotary positions, state carries,
normalizations and final target concatenation retain their original operations.
The original model stays untouched. A finally block clears the four projections
of each view, including after interrupted construction.

## Isolated comparison

Pass the same versioned CPU or device int64 IDs, shape `[1, width]`, and a
frozen FP32 teacher in eval mode. The control and candidate calls below are
separate executions for an exact comparison. Neither changes a training worker.

```python
import torch
import architecture
import teacher_cast

with torch.autocast(ids.device.type, dtype=torch.bfloat16, cache_enabled=False):
    reference = architecture.extract_teacher(teacher, ids)
    observed = teacher_cast.extract_teacher(teacher, ids)
torch.testing.assert_close(observed, reference, atol=0, rtol=0)
```

The CPU mirror accepts the adjusted legacy tiny teacher and the research
tiny teacher used by [generated_device](../generated_device/build.py).
Its explicit BF16 reference differs from the ordinary CPU training helper,
which intentionally runs the teacher in FP32. Model and target tensors
must support version tracking. Use an exclusive teacher on the selected
default stream. The CUDA contract accepts the adjusted legacy pilot at the
three widths below. The caller must verify checkpoint, device, software and
teacher identity separately, synchronize and reject asynchronous errors.
Concurrent mutation, untracked storage writes and custom hooks are unsupported.
The helper checks parameter identities, versions and addresses at row boundaries.

## Expected work per rank

The adjusted pilot has 20 encoder layers with model width 640, combined KV
head width 128 and feed-forward width 2,048. The four matrices in each layer
have `640 × (640 + 2 × 128) + 640² + 3 × 640 × 2048` elements. Across all
layers, 98,304,000 BF16 values occupy **187.5 MiB** while extracting a row.
Assume one uncached conversion per matrix per cut and two serial rows per update.

| Positions per row | Cuts per row | Original conversions per update | Cached conversions per update |
|---:|---:|---:|---:|
| 131,072 | 32 | 5,120 | 160 |
| 262,144 | 64 | 10,240 | 160 |
| 524,288 | 128 | 20,480 | 160 |

These counts exclude uncovered projections. They do not measure device traffic,
peak memory or speed. The intervention preserves matrix work. A hardware
comparison would need identical teacher targets, optimizer and restart checks,
all-rank peaks and synchronized updates including setup of each row.

## Generated CPU checks

Run from `experiments/icml2027` with the training dependencies available.

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../..:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s teacher_cast/tests -v
```

The suite covers two complete cuts and a partial final cut, conversion counts,
byte equality, state persistence, changed future IDs, fresh weights on a later
row, exception cleanup and invalid inputs. The 200M count uses meta tensors.
