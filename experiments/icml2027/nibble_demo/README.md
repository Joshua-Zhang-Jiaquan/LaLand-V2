# Generated CPU feasibility check for the M score operation

This experiment computes approximate FP32 scores from the original
[160-byte M codes](../rate_archive/codec.py). It changes accumulation
precision and order. The [bit-exact kernel](../rate_kernel/engine.py)
remains the reference implementation for that protocol. No trained
model, development input or longer reader timing enters this check.

[Development comparison](DESIGN.md) · [Score and word checks](audit.py) · [Independent arithmetic tests](tests/test_numeric_audit.py)

**Numerical caution.** A generated identity basis and valid keys can
change which event wins. For one query a pair with scores 2⁻³⁴ and
2⁻³⁵ under original M produces 0 and 2⁻³⁵ here. Another supplied
test moves a score near 2.47 by more than 0.000002. The generated
timings below cover two ordinary synthetic draws. They establish
neither exact arithmetic nor a guarantee on ranking.

For the development audit use `audit.compute` on the original M book
and authenticated earlier codes. Supply each returned matrix to the
same `rate_archive.Reader` through `audit.Replay` and retain the
original correction. Use `audit.scores` and `audit.words` on the
four ordered comparisons and pass 64 dictionaries to `audit.summarize`.
The stored unseen coefficient scales the remaining native probability
mass. The word check reconstructs that mass before comparing the laws.
The original reader and signed development captures remain necessary
for this replay. The generated tests do not need them.

## Use

Run from `experiments/icml2027` on Linux with AVX-512F, g++ and NumPy.

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m pytest -q --import-mode=importlib -p no:cacheprovider nibble_demo/tests
python -B -m nibble_demo.demo
```

```python
from nibble_demo import Engine, Packed

packed = Packed(codes)
with Engine() as engine:
    output = engine.scores(book, packed, queries)
```

The caller supplies an M book and the matching event-major uint8 codes.
Their width alone cannot authenticate the book that produced them.
The engine builds the pinned source locally, checks CPU flags and removes
temporary files after loading. Keep a single engine for repeated requests.

## Two request shapes

Both paths project all query rows and the mean offset in FP64 with
`codec._query` on every call. Divide by 640 and round each projected
coordinate and the offset to FP32.

* For one query, build 320 tables with 16 FP32 entries each. The first
  160 use individual four-bit coordinates. Each of the remaining 160
  combines two adjacent two-bit contributions. For 64 events at a time,
  use the low and high nibble of each byte as register permutation indices.
  Sum four FP32 streams of 80 contributions, then combine and add the bias.
* For multiple queries, decode the exact 480 FP32 coordinates for at most
  512 events at a time by default. A final row of ones folds the mean into
  the FP32 matrix product. Reuse this scratch space for the next tile.

### Storage boundaries

For 12,288 events, packed bytes occupy 1,966,080 bytes and the pre-scaled
dense matrix occupies 31,457,280 bytes. The M book includes 1,260,160 bytes
of typed arrays. `Packed` pads the last tile to a multiple of 64 events and
rearranges the bytes at write time. Its immutable copy replaces the original
code array in this storage calculation. Repacking temporarily retains the
input and another work array. The demo keeps the original to audit scores.

The one-query tables take 20,480 bytes and a full batch tile takes 985,088
bytes. The 258-row FP64 projected directions and bias take 992,784 bytes
before casting to 496,392 FP32 bytes. The returned matrix takes 12,681,216
bytes and its finite check uses a transient 3,170,304-element Boolean array.
These counts exclude the query input, NumPy casting and BLAS workspace,
Python objects, compiler and library. No decoded history persists. Both
paths still visit every event.

## Observations on generated arrays

The demo fits each book to 1,024 generated Gaussian rows. It generates
12,288 independent rows for the archive and replaces nine of 258 generated
queries with archive rows to check large magnitudes. The single query
is row two, counting from zero. Test fixtures use a separate stream.

On one Xeon Max 9462 CPU thread, six alternating order pairs per shape
and seed gave the following process CPU medians. Each single measurement
averages eight calls. Each batch measurement uses one. Ratios are medians
of paired packed time divided by warm [dense Q time](../rate_kernel/measure.py).
Every timed call includes its projection and any table construction or
decoding. Compilation, synthetic fitting, encoding, repacking and dense
pre-scaling occur before scoring. Repacking alone took 3.21 and 1.70 ms
on the two seeds in this run.

| Seed | Queries | Dense ms | Packed ms | Paired ratio | Max absolute change from M |
|---:|---:|---:|---:|---:|---:|
| 9214 | 1 | 1.158 | 0.432 | 0.376 | 2.38e-7 |
| 9214 | 258 | 31.953 | 31.474 | 0.981 | 1.67e-6 |
| 9241 | 1 | 1.136 | 0.452 | 0.390 | 2.38e-7 |
| 9241 | 258 | 32.461 | 31.651 | 0.969 | 7.15e-7 |

All 24 process pairs and 23 of 24 wall pairs were at or below 1.30.
The largest reference magnitude was 2.54252. The highest-scoring
event was unchanged in these generated checks. The largest change between
single and batch evaluation of the same query was 9.54e-7. The mean absolute
difference between dense Q and original M ranged from 0.0356 to 0.0371.
The arithmetic changes above are measured against M at the same query shape.

These are brief engineering observations after exploring tile sizes and
scaling choices on other generated arrays. Times depend on CPU contention,
BLAS and cache state. FP32 accumulation can change rankings near ties and
error can grow with input scale. These numbers establish no error bound,
language quality, whole-reader latency or GPU performance.
