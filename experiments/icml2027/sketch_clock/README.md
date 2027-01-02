# Incremental CPU cost of the bounded address reader

[Fixed 16K protocol](../sketch_trial/DESIGN.md) · [Native index](../sketch_index/README.md) · [Probability law](../sketch_law/README.md)

Measure the extra work of one external address policy given causal F2
decoder states and normalized native scores. A request uses one index
for 16,128 prompt positions and 256 serial predictions. The native F2
second query remains enabled when producing the supplied trace. The
second external address search is a different operation.

## Callable interface

Run from `experiments/icml2027` with the dependencies listed below. Supply
an already authenticated single document, its frozen Transform and all
four fitted coefficient vectors. Keep those inputs unchanged throughout
the request.

~~~python
from sketch_clock import measure, verify

run = measure(words, states, trace, transform, weights, mode)
checked = verify(run, words, states, trace, transform, weights)
print(run.index_bytes, run.totals, checked)
~~~

* `words` is a uint32 vector of length 16,384. `states` is a
  16,384 × 640 matrix of FP32 values or uint16 BF16 bit patterns.
  State t must precede emission of word t. Caller authentication is
  essential. Array shapes cannot establish causality.
* `trace` uses the original [column contract](../sketch_trial/addresses.py).
  Provide first-occurrence columns, nknown, dictionary, top_id, top_lp,
  pred, high, entropy, y, target and fingerprint. The score adapter
  reads only prompt columns during setup and only already accepted
  columns during each prediction. A new word enters the adapter
  after acceptance. The final ID has no following prediction.
* `weights` maps L, S, F and R to distinct or shared FP64 vectors of
  length 40. Each request uses a single `mode`. Supply S fitted on all
  192 fitting rows for the intended development timing.
* `run.nll`, `run.hit`, `run.pred`, `run.clipped`, `run.offered`,
  `run.reserved` and `run.repeated` are private length-256 arrays.
  `run.codes` and `run.second` record the original and second keys.
  `run.final` stores per-step counts, adjusted probabilities, corrections,
  normalizers, mass repairs, the reserved ID and candidate digest.
  Use the first `size[i]` entries in row i of `listed` and `delta`.
  `run.first` holds the same fields for the initial S in F and R.
  Neither private record is used by later predictions.
* Keep each Run private. The timing totals, counts and byte inventories
  support a separate aggregate report. This package does not open a
  corpus, load a neural model, fit coefficients or choose a policy.

## Work inside each request

Prompt projection uses 63 chunks of 256 rows with the frozen signs,
center, spread and clipping. Temporary prompt projections and codes are
released after each chunk. At prediction time only the current real
query is needed. All policies insert its original code once per accepted
ID. L uses the dedicated lexical entry point and zeroes agreements.
Semantic tables are still maintained on insertion.

| Mode | First probe | Extra probe | First fit | Final fit | Max postings | Max final IDs |
|---|---|---|---|---|---:|---:|
| L | Lexical | none | L | same | 32 | 47 |
| S | Lexical and semantic | none | S | same | 64 | 79 |
| F | Lexical and semantic | original | S | F | 96 | 111 |
| R | Lexical and semantic | feedback | S | R | 96 | 111 |

Only one S forecast runs in either F or R. R maps representative
positions back to the returned first-pass codes and applies the original
probability-weighted sign update. No archive rescan or second code
transcript is needed. Both second passes fetch only the 32 additional
slots. Agreement always uses the original code. Rebuild the final
features on the union so duplicate positions and words across passes
count once.

The row adapter binds private copies of the original top-order and
posting functions to one position. The representative radix uses the
current cursor plus two, which exceeds every available address. The
ordered suffix, bit agreement and recency priorities are unchanged.
The 40 feature expressions have a dedicated single-row implementation
because the upstream batched constructor checks a whole sequence and
the full fitted frequency table. The adapter reuses the original
recency calculation, feedback reduction, Batch, prediction and target
scoring. It reads the current accepted ID and exact target probability
only after the final forecast.

## Recorded work

`run.clocks[clock][phase]` is a sum of consecutive elapsed nanoseconds.
The keys are `cpu` for process time, `thread` for current-thread CPU time
and `wall` for monotonic elapsed time. `run.totals` sums each clock's
phases. `run.calls` counts phase visits. `run.zero_ticks` records how
often the corresponding timestamps failed to advance. An unvisited
phase has zero visits. A visited phase with zero elapsed ticks has
unresolved duration. Inspect all clocks before interpreting tiny
differences. Bookkeeping and clock calls introduce overhead into the
next interval. Host contention affects wall time.

| Phase | Included operations |
|---|---|
| init | Construct one native index and check its byte counts |
| trace_setup | Initialize the offline score-column resolver on the committed prompt |
| prompt_projection | Project, standardize, clip and encode each accepted prompt chunk |
| prefill | Insert each prompt chunk into all tables |
| native_row | Check current cursor and native top 16, restore winner tie order and expose visible scores |
| query_projection | Project and encode one pre-emission state |
| first_retrieval | Query 32 or 64 slots, resolve evidence and collect word statistics |
| first_features | Deduplicate, exclude the reserved ID, gather supplied scores, select representatives, compute features and build the law |
| first_prediction | Apply the fitted corrections, normalize and choose the greedy winner |
| feedback | R only. Reuse supported S codes and listed probabilities for the revised key |
| second_retrieval | F and R. Query and resolve 32 new slots and join the returned evidence |
| second_features | F and R. Build features on the combined candidates |
| second_prediction | F and R. Apply the final coefficients and compute the forecast |
| observe | Read the accepted ID and supplied exact score and check the target loss |
| commit | Insert one accepted word and its original code |
| trace_commit | Check repetition and update the offline score resolver |
| record | Save private result arrays, flags and digest, then release row references |
| release | Verify the terminal cursor and close the native index |

A decoder-only sum can omit the explicit recording and trace adapter
phases. Native ordering and dictionary gathers inside feature construction
still consume time. Retain the full totals for comparison. Input checks,
compilation, allocation of private output arrays, result packaging and
the entire reference replay are outside the clocks. The trace supplies
neural states, native top-16 selection, entropy, normalized per-word
log probabilities and the accepted target score. Their computation and
storage are outside these clocks. These timings cannot establish total
model latency, free generation cost, GPU throughput or longer-window
behavior. Compare policies on the same inputs with balanced order.
The generated smoke command below makes one pass in fixed order and
supports no speed ranking.

## Storage

| Payload | Bytes |
|---|---:|
| Native index at 16,384 | 7,424,072 |
| Of which persistent native arrays | 7,424,048 |
| Projection, transform and four supplied coefficient vectors | 2,314,544 |
| Offline ID-to-column resolver | 992,280 |
| External dictionary | 256 × number of unique columns × 4 |

The native count comes from the open handle and includes 24 control
bytes. Only the native index is retained search history. Fixed model
inputs, the trace-only resolver, dictionary, offline neural matrix,
audit arrays, Python objects and transient workspaces are separate.
The prompt conversion has a largest FP64 input chunk of 256 × 640
values. The projected signs occupy 640 × 64 FP64 values. The formula
for the native allocation at 524,288 is 13,518,920 bytes. This is
storage arithmetic only.

## Verification

The separate `verify` call reconstructs the immutable batch reference
on all 256 positions. It checks exact code arrays, greedy choices,
accepted masks, candidate and support counts, and an exact byte digest
of row sizes, IDs, native log probabilities, 40 FP32 features and
representative addresses. It compares each listed probability, delta,
residual, scale, mass repair, log normalizer and target NLL with absolute
tolerance 1e-12. A vectorized matrix product can have a different FP64
reduction order from a single-row product. Any different second key
or decision fails even at a numerical tie. The return value includes
the largest two absolute errors. Replay requires extra memory and
index construction and never contributes to the measured request.

Use Python with NumPy 1.26.4, a C++17 compiler and the matching
`sketch_trial`, `sketch_index` and `sketch_law` packages. Set
`UPSTREAM` to their ICML experiment root for a split checkout.
Use the current experiment root when the packages are integrated.

~~~sh
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:${UPSTREAM:-$PWD}:$PWD/../hl-block200:$PWD/../.."
nice -n 15 python -B -m unittest discover -s sketch_clock/tests -v
nice -n 15 python -B -m sketch_clock.tests.generated
~~~

The generated checks cover both supported input precisions, absent and
tied native winners, no evidence, duplicate postings, suffix edits,
native probe, scoring and commit counts, the equal-query control and rejection
of altered features or clocks. The score dictionary uses NaN for every
future column. A guarded replay also rejects early reads of actual IDs
and target probabilities.
