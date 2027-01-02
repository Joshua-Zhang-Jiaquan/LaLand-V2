# Guarded CPU projection for the bounded reader

This optional transform reuses the [registered projection](../sketch_trial/projection.py),
its immutable signs and the supplied fitted arrays. The original reader,
training code, moments and defaults are unchanged.

```python
from sketch_projection import Transform

guarded = Transform(fitted.center, fitted.spread, fitted.frequency)
codes, real = guarded.apply(states, suffix=256)
```

The class subclasses the original `Transform` for compatibility with
the [serial reader](../sketch_clock/README.md). Inputs have 640 columns
of native-endian BF16 bit patterns in NumPy uint16 or FP32 values in
float32. Each state must already precede the token it predicts.
`apply` returns one uint64 code per input and the clipped FP64 coordinates
of the last `suffix` queries. `raw(states)` returns all 64 uncentered
FP64 projections per row. `eligible(states)` reports the per-row
arithmetic test separately from the dispatch policy.

## Exactness condition

Let p be 8 for BF16 or 24 for FP32, including the implicit leading bit.
For a nonzero finite term let e be the exponent field, raised to one
when the field is zero. This gives subnormals their true least-bit
weight. Exclude both signs of zero from the extrema. For one row let
D be the largest e minus the smallest e.

In units of 2 raised to `min(e) − 127 − (p − 1)`, every term is an
integer of magnitude below 2 raised to `p + D`. The signs are exactly
±1. Any partial sum of up to 640 signed terms has integer magnitude
below 2 raised to `p + D + 10`. Thus every product and partial sum is
exactly representable in FP64 when

```text
p + D + ceil(log2(640)) ≤ 53
BF16   D ≤ 35
FP32   D ≤ 19
```

The smallest possible nonzero unit is 2⁻¹⁴⁹ and the largest possible
sum has magnitude below 2¹³⁸. Both are normal in FP64. This argument
requires ordinary IEEE binary64 multiplication and accumulation of
the dot products with exact widening. A backend using reduced precision
or other approximate matrix arithmetic needs separate validation.

Only certified rows enter matrix multiplication. Rows containing only
zeros, rows outside the bound, and blocks with fewer than eight eligible
rows use the original unoptimized einsum. Any matrix-product row with a
zero coordinate is recomputed by the original reduction to preserve
the sign of zero after cancellation. Nonfinite inputs raise an error.
The same registered centering, scaling, clipping and packing follow
projection. A change in later rows can change which implementation runs
for earlier rows, whose output bits must stay identical.

## Memory and scope

The transform processes up to 256 rows at a time. One FP64 input block
uses 1.25 MiB and one result block uses 128 KiB. Other temporaries include
exponent masks, row selection, BF16 expansion, fallback arrays and BLAS
workspace. These block sizes describe individual arrays. The returned
codes take eight bytes per position and the real suffix takes 512 bytes
per retained row. Calling `raw` requests a full output matrix.

## Generated checks and timings

From `experiments/icml2027` with the sibling reader packages available,
run the following commands.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nice -n 15 python -B -m unittest discover -s sketch_projection/tests -v
nice -n 15 python -B -m sketch_projection.bench
```

The tests compare raw and clipped coordinates by uint64 bit pattern,
plus every packed code. They cover exponent boundaries, integer-ratio
sums, subnormals, signed zeros, cancellation, mixed ranges, strided
inputs, nonfinite values, future edits and changes in chunk size.

The generated benchmark uses NumPy 1.26.4 with one CPU thread. It
alternates measurement order over ten pairs per case. Each sample
averages two 256-row calls or 32 single-row calls. Both transforms
return a one-row real suffix. The inputs use generated normal values
and wide-range variants. Every measured pair checks the output bytes.

| Input | Rows | Eligible | Original CPU µs | Guarded CPU µs | Original wall µs | Guarded wall µs | CPU ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 256 | 256 | 2837.003 | 839.071 | 2847.913 | 840.377 | 3.381 |
| FP32 | 256 | 256 | 2793.399 | 776.841 | 2797.305 | 778.256 | 3.596 |
| Mixed BF16 | 256 | 224 | 2833.898 | 1186.182 | 2840.577 | 1187.289 | 2.389 |
| Wide BF16 | 256 | 0 | 2840.643 | 2960.495 | 2842.290 | 2965.538 | 0.960 |
| BF16 | 1 | 1 | 29.879 | 30.442 | 30.049 | 30.465 | 0.982 |
| FP32 | 1 | 1 | 26.282 | 26.822 | 26.308 | 26.852 | 0.980 |

Times are medians per call. The ratio is original CPU time divided by
guarded CPU time. Single-row calls retain the original implementation.
All-wide inputs pay for a guard that selects no rows. These synthetic
timings exclude model execution, candidate search and scoring. The
fraction of eligible states and the end-to-end benefit on an actual
workload remain unmeasured.
