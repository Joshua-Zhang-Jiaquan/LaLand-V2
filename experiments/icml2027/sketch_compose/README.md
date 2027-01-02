# Composing a global lexical forecast with a local reader

Use three independent, ranked [sketch_law forecasts](../sketch_law/README.md)
for the same prediction positions and native distribution. Keep their arrays
unchanged. This operation uses only pre-observation values.

~~~python
from sketch_compose import compose

forecast, work = compose(global_lex, local_lex, local_reader)
score = forecast.observe(labels, target_logp)
~~~

The new forecast lists the union of the three supports in ascending token ID
order within each row. A missing correction contributes zero. With G for
global lexical, L for local lexical and R for the local reader, the FP64
correction for a word is

~~~text
delta = clip(G.delta + (R.delta − L.delta), −12, 12)
~~~

This subtraction keeps the local reader's change relative to its local
lexical baseline. The component deltas already include their fitted smooth
bounds. Apply just the final hard clip. The new Batch holds a single
unused zero feature column to satisfy the Batch schema. Use the returned
Forecast directly for prediction and observation.

## Checks

* The lexical lists have at most 47 words each. The local reader has at
  most 111 and must include every local lexical ID. The union limit is 143,
  allowing 15 shared leading words, 32 global postings and 96 local postings.
  Smaller and tied supports are valid.
* All three batches must share the native winner, its log probability, the
  reserved unlisted ID and its log probability in each row. Each shared
  word must have exactly the same native log probability across lists.
  A newly listed word cannot exceed the common reserved maximum except
  for the registered FP32 rounding of that maximum. The caller authenticates
  the native distribution and committed prefixes. Unlisted probabilities
  outside the union cannot be checked individually here.
* Recompute listed native mass, any rounding repair, unlisted mass and the
  normalizer on the union. The original Batch, greedy helper and Forecast
  observation method retain the native tolerance, lowest-ID tie policy
  and exact target-log-probability handling. The result arrays are read-only.

## Counters

| Field | Meaning |
|---|---|
| `rows` | Prediction positions |
| `listed` | Sum of union widths |
| `max_listed` | Maximum union width |
| `clipped_entries` | Pre-clip values strictly outside [−12, 12] |
| `clipped_rows` | Rows with at least one such value |
| `adjusted_rows` | Rows with positive native mass repair |
| `max_adjustment` | Maximum native mass removed from a row |
| `sum_adjustment` | Total native mass removed across rows |

Counters are JSON numbers. The clip counts concern the composed correction.
The later `Score.clipped` field concerns tiny negative target losses from
rounding. The support limit describes the final union. Computing all three
inputs still costs work and must be included in any reader cost comparison.

## Generated tests

Run from `experiments/icml2027` with the matching `sketch_law` package.

~~~sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 15 python -B -Werror -m unittest discover -s sketch_compose/tests -v
~~~

The dense reference enumerates every word on 23 generated rows, including
all unlisted targets. Tests also cover cancellation, both clipping
directions, exact ties, one-word support, FP32 rounding, union mass repair,
maximum widths and incompatible inputs. No fitted or development scores
are required.
