# Direct FP32 vocabulary gradients

This isolated CPU experiment tests a proposed reduction in temporary storage and copies during streamed backward. Both arms use [stream_cast](../stream_cast/README.md) to reuse one detached BF16 vocabulary prefix per row. The generated comparison covers the research and control heads. No training job, model release or admission gate changes.

## Hypothesis

The [current gradient](../architecture/vocabulary.py) casts each active BF16 gradient to FP32. The gradient of the [fresh prefix slice](../stream_cast/candidate.py) must also pad this result back to the master table. In eager execution that second operation may allocate a zero-filled FP32 table and copy the active FP32 rows into it.

The [candidate](candidate.py) puts a fresh metadata-only full-table view at the corresponding point of every projection. Its first-order backward allocates a new contiguous FP32 gradient, converts the incoming BF16 values directly into its prefix and zeroes the tail. The embedding path still contributes gradients to padding and mask IDs. No backward buffer is shared across projections. Autograd owns the additions to the tied parameter. A different execution order can round differently even with FP32 additions, so any byte mismatch rejects the candidate.

For active and full element counts `T` and `M`, the hypothesized baseline moves `6T` bytes to cast, `4M` to zero and `8T` to copy. The candidate moves `6T + 4(M − T)` bytes. This conditional estimate excludes the vocabulary GEMMs and ordinary gradient accumulation.

| 248,070 active rows of 248,320 | Active FP32 temporary | Logical bytes avoided per projection |
|---|---:|---:|
| Width 256 | 242.26 MiB | 726.77 MiB |
| Width 512 | 484.51 MiB | 1,453.54 MiB |

An allocator can reuse storage and a backend can lower these operations differently. The estimates establish neither peak savings nor speed. The [trace](trace.py) records CPU ATen operation counts and shapes for one 17-by-5 active gradient and a 20-by-5 table. It prints the actual counts and exits unsuccessfully if the expected pattern is absent. Check profiler coverage and the backend before interpreting a mismatch.

## CPU verification

Use a fresh external output file and the existing research environment. From the repository root run

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m projection_grad.trace
python -m pytest --import-mode=importlib -q experiments/icml2027/projection_grad/tests
python -m projection_grad.compare --out "${CPU_OUT:?set CPU_OUT to a new file}"
```

The [unit tests](tests/test_projection.py) cover signed zero, noncontiguous derivatives, mixed signs, repeated tied IDs, separate storage, empty cuts and gradients before clipping. The [two-rank check](compare.py) privately binds new model and update factories in copies of [stream_update's CPU fixture](../stream_update/cpu.py). Both paths enable row cast reuse. It retains the original five tiny model cases, two updates, generated labels, checkpoint replay, DDP accumulation, clip norm and exact model, gradient and AdamW comparisons. Each case also requires one candidate backward per original forward projection across both ranks. No live worker globals are replaced.

## What reproduced

The [two-rank CPU comparison](evidence/gloo.json) produced identical files in two fresh process groups. The reference and candidate matched bit for bit on the recorded objective, gradients, updated model and AdamW state through two updates in each of five generated cases. Both paths used row cast reuse. Across both ranks there were 180 padded gradients for each of the lexical, tied refinement and latent variants and 256 each for the causal and conventional variants. All 1,052 matched their original forward entry counts. The [small eager trace](evidence/trace.json) found one active copy instead of two in the derivative. The candidate cleared only the trailing rows.

The [allocation probe](storage.py) then exercised the actual matrix dimensions of each vocabulary head, using generated values and gradients. The profiler measured one backward through the vocabulary view, excluding the projection GEMM. In each comparison, the returned FP32 gradient had the same bytes as the reference. We repeated the probe in fresh processes with the treatment order reversed. Each pair reproduced its exact report. All 11 focused tests passed.

| Full head | Reference allocated | Candidate allocated | Fewer bytes allocated | Reduction |
|---|---:|---:|---:|---:|
| [248,320 × 256](evidence/storage-256.json) | 508,303,360 B | 254,279,680 B | 254,023,680 B | 242.26 MiB |
| [248,320 × 512](evidence/storage-512.json) | 1,016,606,720 B | 508,559,360 B | 508,047,360 B | 484.51 MiB |

These are sums of positive self CPU allocation events in the specified scope. The reference contained a full gradient and a temporary for 248,070 active rows. The candidate contained only the full gradient. These results say nothing about an H100 allocator, peak live memory across a step or training speed. The CPU profiler printed a device discovery warning with accelerators hidden. All captured events here were on CPU.

Set `PROBE` to an empty absolute directory outside the repository. Run each shape in a fresh process on a machine with room for the table, upstream tensor and both reference allocations.

```bash
for d in 256 512; do
    python -m projection_grad.storage --width "$d" --out "$PROBE/a-$d.json" || exit 1
    python -m projection_grad.storage --width "$d" --reverse --out "$PROBE/b-$d.json" || exit 1
    cmp "$PROBE/a-$d.json" "$PROBE/b-$d.json" || exit 1
done
python -m projection_grad.review
```

A separately reviewed hardware experiment must repeat the operation, numerical comparison and baseline replay before measuring synchronized full-update throughput and memory against row cast reuse. No worker release or training configuration changed.

The [generated S17 comparison](../projection_profile/README.md) implements that isolated test. CPU checks and the source rehearsal passed. Hardware measurement remains pending.
