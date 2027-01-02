# Single-row GR replay on one CPU thread

[Paired timing protocol for trained inputs](DESIGN.md)

This optional implementation keeps the [serial reader](../sketch_stream/README.md)
and its single index. It scores 256 accepted positions after 16,128 prompt
IDs. The older 12,288 positions supply lexical IDs only. The last 4,096
positions supply pre-emission decoder states. The same top-16, trained
pointer and prefix-only dictionary scores are required on input.

## Interface

From `experiments/icml2027` set the numerical thread counts before importing
NumPy. The [native feature packer](../sketch_features/README.md) and
[shared index](../sketch_shared/README.md) compile their existing pinned C++17
sources in temporary directories. This package adds no new native code.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
ulimit -v 210000
python -B -m unittest discover -s sketch_stream_fast/tests -v
python -B -m sketch_stream_fast.bench
```

For authenticated inputs the caller can use the original request shapes.

```python
import sketch_stream
import sketch_stream_fast as fast

fast.warm()
args = x, bits, trace, transform, weights
retained = fast.replay(*args)
proof = sketch_stream.verify(retained, *args)
lean = fast.replay(*args, retain=False, mark=mark)
```

`mark` receives the same phase names in the same order. The outer caller
times entry through return. Compile and warm first, run verification off
the clock and compare all lean decisions, work and NLLs with the retained
request. The original reader is still the serial control. The bulk verifier
requires exact decisions and counts, with absolute tolerance 1e−12 for
continuous quantities. Stop on any failure. This prototype does not
authenticate sources, fit parameters or select policies.

`fast.Reader` also supports incremental calls through the same `prefill`,
`forecast`, `accept` and `close` interface, including `dense=True` for native
log probabilities in ID order. The caller supplies aligned current values.
Never mutate the transform, scores or weights during a request. Only
`accept` commits a new word, using the original key.

## Aggregate timing checks

[The paired reducer](paired.py) takes 16 complete measurements in
registered order. Each row contains `index`, `order`, `original` and
`optimized`. Each implementation has three clocks, and each clock
has integer nanoseconds and phase counters. Give the reducer fresh
measurements for both arms after all correctness checks. The recorder
must check the ordered marks before reducing the clocks.

~~~python
from sketch_stream_fast.paired import summarize, render

report = summarize(rows)
table = render(report)
eligible = report["process_gate"]
~~~

The gate uses integer totals and wins, so rounding the printed ratios
cannot affect the decision. The table contains no indexed pairs.

## Changes to the implementation

- Private [bindings](../confirmation_training/binding.py) reuse the
  original forecast and replay loops. These bindings preserve phase
  boundaries, score visibility, index writes, the trace resolver,
  observations and recorded work. They leave the original modules intact.
- The existing [guarded projection](../sketch_projection/README.md)
  batches only prompt rows whose binary reductions are exact. Other rows
  and cancellation zeros use the reference reduction. A one-row projection
  always takes the original path. The optimization applies to the original
  transform type. Custom transform subclasses keep their supplied methods.
- The pinned feature packer emits sorted, distinct IDs. One ranked row
  requires neither grouped sorting nor a general segmented search. The
  adapter checks IDs, scores, shape, native mass and residual ranking.
  It keeps the reference FP64 matrix-vector product, NumPy reduction order
  and nonlinearities. The first maximum in sorted order wins listed ties.
  An equally ranked reserved ID also participates by minimum word ID.
- Feedback gathers representatives from the first local read. Duplicate
  positions have the same prior code. Only the address changes. The
  original key still scores every posting. The per-coordinate FP64
  reduction follows the existing candidate order.
- The global and local lexical forecasts and both local predictions are
  computed even when `retain=False`. The local lexical IDs must be included
  in the local reader. The sorted union uses global lexical and local
  reader IDs and verifies shared scores. Add corrections in the original
  order, clipping only after local reader minus local lexical plus global
  lexical. Recompute native mass repair and the reserved winner on that union.


## Generated verification and timing

Two complete synthetic requests exercise duplicates, ties, unseen
words, clipping and wide supports. The tests compare the retained
arrays and lean outputs byte for byte with the serial control and
run the unchanged bulk verifier. They also exercise chronology guards,
edited future tokens, malformed inputs, FP32 and BF16 states, maximum
143-word support, a zero residual and rounded target scores.

The benchmark times four paired repetitions per fixture. It alternates
the execution order, includes all phase callbacks, prefill, projection,
index allocation, predictions, acceptance, closing and return, and
checks the sum against the enclosing process CPU clock. It excludes
fixture generation, compilation, warm-up and verification. The clock
and ratios are descriptive for these two generated requests. The
following means use Python 3.12 and NumPy 1.26.4 on one CPU thread.

| Generated case | Control ms | Optimized ms | Control / optimized | Median paired ratio | Max law error | Max NLL error |
|---|---:|---:|---:|---:|---:|---:|
| compact | 842.97 | 273.94 | 3.077 | 3.080 | 3.553e-15 | 3.553e-15 |
| wide | 842.75 | 311.40 | 2.706 | 3.018 | 6.661e-16 | 8.882e-16 |

In the compact case, the combined time of the two lexical phases fell
from 281.15 to 65.21 ms per request. The two predictions together fell
from 273.24 to 62.60 ms and composition fell from 99.46 to 32.64 ms.
The wide case showed more variability in the first prediction phase.
An earlier capped run measured ratios of 3.053 and 3.013 on the same
fixtures. No repetitions were dropped. The run tabulated above reached
120,876 KiB peak RSS and 201,996 KiB peak virtual size.

The compact request listed 6,071 entries with maximum width 28, clipped
2,713 entries and changed 201 second addresses. The wide request listed
16,625 entries with maximum width 83, clipped none and changed 170
second addresses. Both retained exactly the same discrete decisions
and work as the original. The bulk errors are absolute maxima.

Each index uses 7,333,976 bytes. The ID resolver adds 992,280 bytes.
These figures exclude input traces, weights, state arrays, feature
buffers, scratch arrays and the interpreter. The Linux benchmark also
reports peak RSS and virtual memory from `/proc/self/status` for the
whole Python process including warm-up and verification. The prompt
and per-emission model states and native probabilities have already
been computed. These checks measure no trained quality, deployment
latency, neural inference, GPU throughput or general speed guarantee.
