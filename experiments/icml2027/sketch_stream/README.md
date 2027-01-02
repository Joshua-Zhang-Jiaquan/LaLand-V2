# Serial GR reader

This is the incremental form of the [short neural, long lexical reader](../sketch_local/DESIGN.md).
A single [shared index](../sketch_shared/README.md) stores 16,384 token IDs
and 4,096 local context codes. The decoder starts fresh on the 4,096-token
crop. All native scores, including scores for older lexical candidates, must
come from that short pass.

## Verified shared-index measurements

[All checks and timings](TABLES.md) · [Reader comparison](../sketch_local/README.md) · [Clock aggregation](../sketch_stream_report/__init__.py)

All 64 development documents passed comparison with the reference implementation. The discrete results agreed on 16,384 accepted targets, and maximum continuous error stayed below 10⁻¹². The shared index occupies 7,333,976 bytes for this layout. This saves 6,187,056 bytes compared with storing both reference indexes. The [inventory](TABLES.md#storage-per-request) separates model inputs, the trace resolver, coefficients and temporary working storage.

We timed one replay each on the first 16 documents, with four per domain. The median was **846.42 ms of process CPU** and 3,045.47 ms elapsed on a shared host. The timed stage begins with accepted IDs, 4K states and native scores in memory. It includes constructing both parts of the index and consuming 256 predictions. It excludes the decoder, disk input and full vocabulary scoring. No full request speedup follows from these timings.

The two lexical scoring phases consumed 4.466 CPU seconds across all 16 replays, the first and second semantic predictions together used 4.442 seconds and combining the corrections used 1.600 seconds. All three retrievals together used 0.599 seconds. Optimize repeated candidate scoring first and retest against both numerical and prefix controls.

Repeating the reduction of the same clocks produced identical bytes. The private timing summary has SHA-256 `42a0b67f392c54b7345aeb4513e254977cfbf14fa85675b4da9c9e7feb877e17`. The linked measurement receipt has SHA-256 `c9d7a139aa6d5de68b24ae6cea16d210a72d28e93e6a02dcc7f5fdd7b348edc1`. The public table contains aggregate times only.

## Prediction and acceptance

Use the original fitted transform and the four frozen FP64 heads. The F head
is supplied for reference parity. The serial path evaluates L twice, S once
and R once per prediction. Keep those inputs unchanged during a request.

```python
from sketch_stream import Reader

with Reader(transform, weights) as reader:
    reader.prefill(prompt, prompt_bits)
    for state, native in decoder_rows:
        law = reader.forecast(state, native)
        # The caller can now use law.pred or sample the combined distribution.
        word = choose(law)
        reader.accept(word)
```

- `prompt` contains exactly 16,128 accepted uint32 IDs. `prompt_bits` contains
  3,840 rows of 640 FP32 values or uint16 BF16 bit patterns. Each state
  precedes its corresponding local token. The first 12,288 IDs receive no
  codes. Global and local queries begin at positions 16,128 and 3,840.
- Supply one current state of shape `(1, 640)` and a
  [Native row](../sketch_clock/rows.py) with the current native ranking,
  entropy, global column resolver and visible word scores. Each view uses
  its own counts, positions and recency. An older word can have a visible
  score without a local occurrence. Caller authentication of the decoder
  states and scores is essential.
- The default expects only score columns from the committed trace. For a
  live single-emission row with all 248,070 native log probabilities in ID
  order, pass `dense=True` to `forecast`. The caller computes and validates
  that full distribution. The reader checks the direct ID map on each bounded
  lookup, including both local searches. Only accepted postings introduce
  extra words beyond the native leaders. The replay path always uses the
  original compact trace.
- GL reads 32 global lexical slots. LL reuses the lexical portion of the
  initial 64-slot local search with its bit agreements cleared. Only LS
  determines the revised local query. LR adds 32 slots at that address and
  uses the original query for agreement. GR [composes](../sketch_compose/README.md)
  GL, LL and LR before the target is read.
- `forecast` returns a ranked [Forecast](../sketch_law/README.md) for one
  position. Its listed words are in `law._batch.words`. The other words
  share the native residual multiplier. For an observed ID and its exact
  native log probability use `law.observe(y, lp)` on length-one int32 and
  FP64 arrays. Observation does not advance the reader. `accept` writes
  the ID once with the original key, then clears `reader.pending`.

## Offline replay and separate verification

```python
from sketch_stream import replay, verify

run = replay(x, bits, trace, transform, weights)
checks = verify(run, x, bits, trace, transform, weights)
```

Use uint32 `x` of length 16,384 and `bits` of shape `(4096, 640)`. The
[crossed trace](../crossed_capture/README.md) must expose global dictionary
columns in first-occurrence order. The replay constructs one TraceMap from
the full accepted prompt, then adds newly seen words after acceptance.
The fields `y` and `target` are read one row at a time after composition.

Keep `run` private. Its `nll`, `pred`, `hit` and `clipped` arrays cover the
256 GR positions. Each retained step contains GL, LL, LR and GR forecasts
and the GL, LL, LS and LR search evidence. The work counters separate
clipped composition changes, numerical repairs and posting counts.

Run verification outside timing. It authenticates the fingerprint and
column alignment through the offline panel, reconstructs the global lexical
index with zero keys, and recomputes all local proposals independently.
It checks every posting and its coordinates, prior code, suffix length,
agreement, count, latest position, channels, representative, native score,
candidate features, first and revised query, greedy ID and clipping. IDs,
features and decisions must agree exactly. Log corrections, listed and
residual probabilities, normalization and loss allow absolute error up to
`1e-12` for FP64 matrix reduction order. A disagreement blocks a cost comparison.

## Cost boundary

Warm the pinned compiler once with `sketch_shared._library()` before timing.
Use `replay(..., retain=False, mark=timer.mark)` and compare the four output
arrays and `work` exactly to the verified retained replay. The callback takes
one phase name after each operation. Start contiguous wall, process CPU and
thread CPU clocks before the call. Keep total times including recording,
trace adaptation and release, and describe any excluded phases separately.

| Phases in order | Calls each |
|---|---:|
| init, trace_setup | 1 |
| prompt_projection | 15 |
| global_prefill, local_prefill | 1 |
| native_row, query_projection, global_retrieval, global_lexical | 256 |
| local_retrieval, local_lexical, first_prediction, feedback | 256 |
| second_retrieval, second_prediction, composition | 256 |
| observe, commit, trace_commit, record | 256 |
| release | 1 |

Prediction phases include feature extraction and normalization. Compare
prefill and serial work separately with the [full R clock](../sketch_clock/README.md),
preserving the two protocols' own state matrices, dictionary widths, input
checks and recording costs. Report zero clock increments and host contention.
Native index storage is 7,333,976 bytes. The trace resolver adds 992,280
bytes outside that index. Separately account for fixed weights and transform,
caller buffers, dictionary, private audit output and temporary arrays,
including 3,840 cached uint64 prompt keys. These CPU clocks exclude producing
decoder states and native scores. They cannot establish model latency,
GPU throughput or behavior beyond 16K.

## Generated tests

Run from `experiments/icml2027` with Python, NumPy and a C++17 compiler.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -m unittest discover -s sketch_stream/tests -v
```

The fixture includes a distant lexical match, novel words, tied native
winners and forced clipping. Missing future scores and decoder states are
poisoned. The tests release states and accepted IDs separately, change a
suffix and check that prediction through the altered word is unchanged.
They also check the single writer, original-key commits, phase counts,
invalid operations and FP32 replay against equivalent BF16 bits.
