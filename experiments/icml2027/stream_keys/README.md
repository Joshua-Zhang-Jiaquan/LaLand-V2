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
