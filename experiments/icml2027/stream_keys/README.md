# A lexical prompt with local keys collected during decoding

[Language protocol](DESIGN.md) · [CPU protocol](SERVICE.md) · [Batch reference](batch.py) · [Online reader](online.py) · [Streaming audit](verify.py)

The earlier [composed reader](../sketch_local/README.md) gained 0.034522
nats over GL on a reused development panel. Producing 3,840 prompt
states for its local search was expensive. The new reader keeps
the long lexical index but starts semantic search with no stored
keys. It gets a semantic key when it forecasts each continuation
token. Only accepted tokens enter the memory.

| First forecast | Later forecasts | History available to the local search |
|---|---|---|
| GL | S0, one search | Earlier continuation tokens |
| GL | F0, second search with the same query | Earlier continuation tokens |
| GL | R0, second search after a provisional prediction | Earlier continuation tokens |

R0 is the designated online candidate. The neural reader still
conditions on a prompt. This change removes the need to expose
its prompt **states** to the semantic search. The storage reduction
is small because most persistent bytes belong to shared tables.

## End-to-end CPU result

[All times and ratios](SERIAL.md) · [Aggregate records](serial-summary.json) · [Timing protocol](SERVICE.md)

**R0 met all four process CPU limits. It missed the separate
language-quality criteria.** Starting with empty local memory made
the prompt inexpensive. On these short forced continuations, the
learned lexical reader GL matched its cost closely and scored better.
Keep GL as the low-cost reference.

| Path | Median prompt, ms | Median through release, ms | Nats per token | Correct of 528 |
|---|---:|---:|---:|---:|
| N4 · native F2 | 130 | 3,488 | 3.906674 | 180 |
| C16 · calibrated copy | 134 | 3,394 | 3.560947 | 202 |
| GL · learned lexical | 135 | 3,683 | 3.485236 | 202 |
| R0 · add continuation keys | 134 | 3,685 | 3.495943 | 200 |

| Process CPU ratio | Through 8 accepted | Through release |
|---|---:|---:|
| R0 / N4 | 1.063 [1.041, 1.080] | 1.066 [1.055, 1.077] |
| R0 / C16 | 1.087 [1.077, 1.097] | 1.094 [1.084, 1.102] |

The two rows show medians of within-document ratios with central
98.75% intervals. Every individual ratio at both cuts was at most
1.30. Relative to GL, R0 used 1.007 times the CPU time through
release, with a descriptive 95% interval of [0.996, 1.014]. R0
added 0.010707 nats of loss compared with GL [0.003166, 0.018568]
and cost two net correct predictions. Its loss was 0.065005 nats
lower than C16 and 0.410732 lower than N4. The accuracy difference
against GL remains unresolved.

The serial timing set used the first 33 supplied continuation IDs
on 16 familiar histories. The longer offline comparison below used
256 per history across all 64, with a different neural execution.
One cannot infer the serial quality of a 256-token continuation
from either measurement alone.

### Checks

All 64 requests used new state on one prepared F2 BF16 CPU replica
at step 11,778, with both internal queries active. R0 occupied
7,295,576 logical index bytes. Fresh measurements used the same
counterbalanced schedule as the [four-reader study](../sketch_service/README.md),
with R0 taking GR's place. No prior timings entered the analysis.
The authenticated controls from both prior experiments matched.
Independent prefill and emission witnesses reconciled the states and
decisions. R0's timed and untimed losses were identical. No group was
interrupted. Two reductions agreed byte for byte. An independent
calculation verified the four decisions and 678 quantities to a
scaled discrepancy below 1.4 × 10⁻¹⁶. This one-thread experiment
cannot establish GPU latency or free-generation performance.

## Development result

[Paired estimates](TABLES.md) · [Reproducible aggregate](result.json)

**An empty local index lost most of the advantage of GR.** On the
same 64 histories it gave R0 a loss of 3.002074 nats, compared with
3.004065 for GL and 2.969543 for GR. Both GL and R0 got 7,522 of
16,384 tokens right. R0 fixed 212 GL errors and introduced 212
others. The designated quality and revision criteria both failed.

| Comparison | Loss reduction | Simultaneous 95% interval |
|---|---:|---:|
| R0 over GL | +0.001991 | [−0.008537, +0.012519] |
| R0 over GR | −0.032531 | [−0.047682, −0.017379] |
| R0 over calibrated copy | +0.032910 | [−0.007398, +0.073219] |
| R0 over F0 | −0.000776 | [−0.002574, +0.001023] |
| R0 over GL on the first 32 positions | −0.011693 | [−0.026890, +0.003505] |
| R0 over GL on the next 224 positions | +0.003946 | [−0.007127, +0.015019] |

We also counted the contributions from two kinds of targets to the
**overall** GL minus R0 difference. The 946 distant repeats cost
0.003196 nats per target [0.001979, 0.004413]. The 1,240 first
occurrences cost 0.004750 [0.003161, 0.006339]. Both divide by
16,384. Neither result identifies the source of the harm. The change
removed local prompt counts, lexical matches and semantic keys together.
All three search variants lost quality relative to their corresponding
prompt-initialized readers.

## Integrity and cost boundary

Both one-row implementations matched the offline reference on all
16,384 forecasts with maximum absolute discrepancies below 5.4 × 10⁻¹⁵.
The eight prefix changes gave zero discrepancy. Both passes and both
aggregate reductions agreed. Independent recomputation reproduced
all 13 joint contrasts within 2.8 × 10⁻¹⁷.

Across the panel the R0 composition had 349,078 listed entries with
at most 53 per position. There were 22 clipped changes, no residual
repairs and no clipped target losses. The combined live index requires
7,295,576 bytes, saving 38,400 versus GR. The offline reference builds
two distinct indexes for comparison. Any time advantage would come
from avoiding work during prefill. These quality checks did not time
a full request. The [serial benchmark](SERVICE.md) remains separate.

## Reproduce the language check

Use the same aligned IDs, short-model columns and frozen weights as
[the original analysis](../sketch_local/README.md). The following
calls show one history. `states` contains the last 256 pre-emission
rows in the BF16 bit format. In a fresh run the cached states
authenticate the reference, outside any service clock.

~~~python
from stream_keys import batch, report, verify

view = batch.build(words, states, trace, transform, weights)
loss, hit, work = view.observe(words, trace)
ordinary = verify.replay(words, states, trace, transform, weights, view, fast=False)
optimized = verify.replay(words, states, trace, transform, weights, view, fast=True)
~~~

Within the new batch computation, GS, GF and GR denote the global
compositions using only continuation keys. Store those three as
**S0, F0, R0** respectively in the paired results. Preserve the
original GS, GF and GR columns. Use the earlier GL as an exact
control, and C as the aligned calibrated control. The group array
uses [full-prefix occurrence categories](../history_profile/README.md).
Stack all histories in the registered order.

~~~python
summary = report.summarize(losses, hits, groups)
print(report.render(summary), end="")
~~~

## Reproduce the service check

Use the same one-thread decoder and [calibration controls](../sketch_service/oracle.py)
as before. Authenticate all earlier records before beginning. First
prepare the additional [R0 control](service.py) outside the clock.
Execute the four fresh paths in the registered order for each document.
Archive each complete group privately. Recheck its receipts and reduce
the [four-path measurements](cost.py) twice. The aggregate language
tables and service tables measure different sets of tokens.

## Generated checks

Run from `experiments/icml2027` with a local C++17 compiler.

~~~sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -W error -m unittest discover -s stream_keys/tests -v
~~~

The initial cross-check incorrectly compared 40 GL features with a
one-column composition placeholder. The auditor now checks GL against
its own full feature map, requires the placeholder to be zero and
compares the forecast distributions and rankings. The generated cases
exercise ties, repeated keys and the empty first row. They establish
neither trained accuracy nor serving latency.
