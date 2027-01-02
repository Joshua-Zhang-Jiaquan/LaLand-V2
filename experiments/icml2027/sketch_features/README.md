# MAIN-BOUNDEDCPU single-row feature packing

This optional C++17 implementation replaces only the single-row
[`_propose`](../sketch_clock/rows.py) in the serial 16K CPU reader.
It uses the original checked [Batch](../sketch_law/__init__.py) and
[Proposal](../sketch_trial/features.py). It leaves the index, projections,
feedback, scores, coefficients, prediction, commit and all clock boundaries
in their existing functions. The original reader remains available as a control.

## Binding

~~~python
from confirmation_training.binding import bind
import sketch_clock as clock
from sketch_clock import rows
from sketch_features import warm, propose

warm()
forecast = bind(rows.forecast, _propose=propose)
packed = bind(clock.measure, forecast=forecast)
~~~

Call `packed` with the same authenticated arguments as `clock.measure`.
Check the result separately with `clock.verify`. The private copies above
keep all installed module dictionaries unchanged. Run `warm()` before timing
to check the schema and source hash and compile once. Cold compilation
is otherwise included in the first feature time. The Linux binding
expects a trusted local C++17 compiler and an executable temporary
directory. It loads the result locally and removes the temporary files.

`propose(data, native, frequency, t, cap, contextual)` expects the same
prefix-only Read and Native as the existing serial caller. The native
ordering and full frequency table are checked upstream. Supply native-endian
NumPy arrays and keep them unchanged during the synchronous operation.
The binding checks the accessed arrays, dimensions and bounds and copies
noncontiguous or misaligned inputs. It holds the GIL across each native
call. Use one host thread. The adapter never reads `data.prior`, the target
or any future score. As in the reference, native probabilities for leading
words come from the exact top list and other probabilities use only already
committed score columns. Data provenance and consistency of postings for
a given position are the caller's responsibility.

## Bounded computation

* Preserve the sixteenth native ID as the residual maximum. Discard padding
  and occurrences of that ID. Sort at most 111 packed word and slot keys.
  The original slot breaks ties and the least slot supplies the statistics.
* Check at most 96 postings against earlier slots to count each distinct
  position once. This costs at most 4,560 position comparisons, independent
  of the prefix length. Set channel flags before reducing duplicates.
  Prefer the longest matching suffix, greatest bit agreement and newest
  position in that order. Keep lexical-only checks intact.
* Apply NumPy log2 once to the four positive arguments per word, then
  evaluate all 40 columns in FP64 and cast each to FP32. The compilation
  flags disable fast math and contraction. Use the unchanged checked
  probability law for listed mass and top and residual ranking.
* The two C++ calls retain no document state. The raw packing arrays for
  candidate IDs, representatives, scores, metadata, four log arguments,
  three counts and output features use at most
  `111 × (4+4+8+28+32+160) + 24 = 26,220` bytes. This excludes C++ stack,
  array headers, return copies, possible alignment copies and the existing
  Batch and reader allocations. Index storage remains 7,424,072 bytes at
  16K. Compiled code and Python process memory are separate costs.

## Generated checks

From the repository root, use an integrated checkout or set `REFERENCE`
to the directory containing the matching upstream `sketch_clock`,
`sketch_trial`, `sketch_index` and `sketch_law` packages. The initial isolated
commit contains only `sketch_features`.

~~~bash
ROOT=$PWD
BASE=$ROOT/experiments/icml2027
export PYTHONPATH="$BASE:${REFERENCE:-$BASE}:$ROOT/experiments/hl-block200:$ROOT"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 OMP_THREAD_LIMIT=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
cd "$BASE"
nice -n 15 python -B -m unittest discover -s sketch_features/tests -v
nice -n 15 python -B -m sketch_features.bench
~~~

For a separate strict build, run the same generated suite in a fresh
process with undefined behavior and bounds checks.

~~~bash
nice -n 15 python -B - <<'PY'
import unittest
import sketch_features as sf
sf.CXX = (*sf.CXX, "-O1", "-fsanitize=undefined,bounds",
          "-fno-sanitize-recover=all", "-D_GLIBCXX_ASSERTIONS")
suite = unittest.defaultTestLoader.discover("sketch_features/tests")
raise SystemExit(not unittest.TextTestRunner().run(suite).wasSuccessful())
PY
~~~

Synthetic cases cover leading and reserved ties, all 111 candidates, duplicate
positions, channel flags, representative priority, 180 randomized rows,
unaligned and strided views, bounds, score errors, invalid evidence and
source/schema checks. The full generated fixture covers L, S, F and R with
16,128 prompt positions followed by 256 serial forecasts per policy.
All stored non-clock outputs including candidate hashes must match the
serial reference byte for byte. The independent batched replay also checks
candidate bytes, positions, scores and numerical errors at its existing
tolerance of 1e-12. Recheck on the target CPU, compiler and NumPy build.

The timing smoke warms both implementations and alternates their order
on two pairs of the same generated R request. It counts both timed
feature phases including validation and construction of the original Batch.
Thread, process and wall times are returned in nanoseconds. The whole
request includes prompt projection, trace adaptation and recording.
Native model states and scores are inputs. These generated timings cannot
estimate full model throughput, learned quality or a production speedup.

### Local generated smoke

With Python 3.12.3, NumPy 1.26.4 and g++ 13.3.0, the nine tests passed in
both builds. The largest Python peak RSS was 87,224 KiB. Each order below
contributed 512 full feature calls per reader, timed in the release build.

| Invocation order | Original feature CPU ms | Packed feature CPU ms | Original reader CPU ms | Packed reader CPU ms |
|---|---:|---:|---:|---:|
| Original then packed | 234.843 | 100.864 | 623.929 | 485.981 |
| Packed then original | 234.114 | 100.305 | 620.527 | 482.957 |

These thread CPU measurements average 457.97 and 196.45 µs per feature
call. The reader used 22.1% less thread CPU on this repeated generated
request. The largest absolute R differences against the independent batched
law and token loss were 3.89e-16 and 8.89e-16 respectively. The tiny sample
and variable wall times support only the decision to retain the candidate
for a separately controlled measurement.

The serial source and generated fixture used for this check have the
following SHA-256 digests.

| Module | SHA-256 |
|---|---|
| `sketch_clock/rows.py` | `033bc60e9f284da5e2cfe0c46f01762cbdaa7bd69b0776a430d06563f27afca0` |
| `sketch_clock/__init__.py` | `9bab2c686d545abb605a07bbbec99374d176f6a2486579b1281b3c4f2a859199` |
| `sketch_clock/tests/generated.py` | `2b12ad754d6db200da1d6ecabb4ef147cd11ea21fa85c07897fbac7db900c7a9` |
