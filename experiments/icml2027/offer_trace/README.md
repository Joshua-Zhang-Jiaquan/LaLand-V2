# Replay offered successors on frozen traces

Use a fresh [offer state](../offered_copy/DESIGN.md) for each document and
context width. Supply integer IDs and a [native trace](../context_copy/README.md)
for the same 4,096 or 16,384 IDs, including 256 teacher-forced targets.

```python
from offer_trace import evaluate, cross_history

loss, hit, counts = evaluate(ids, trace)
long_lookup_nll = cross_history(full_ids, short_trace)
```

`evaluate` returns 256 FP64 losses in nats and 256 Boolean top-one hits per
reader. The keys are `original` for calibrated copy, `counts` for observed
counts and `expected` for the correction using observed and expected counts.
The adapter queries the recorded FP32 native score for each distinct positive
offer in the accepted prefix. Missing offer scores raise an error. It chooses
all three winners before reading the next ID and its FP64 target log
probability. It then scores the target and updates the shared state.

| Count | Unit |
|---|---|
| `exact`, `short`, `empty` | Positions on each lookup path, totaling 256 |
| `multi` | Positions with at least two distinct positive offers |
| `with_history` | Multi-offer positions with at least one retained offer ID |
| `eligible` | Multi-offer positions where the accepted ID was offered, measured after prediction |
| `native_accesses`, `max_offers` | Sum and maximum of distinct positive offers per position, excluding trace validation |
| `changed`, `loss_changed`, `top_changed` | Positions per reader where the forecast, target loss or winner differs from the original |
| `ambiguous` | Positions per reader where a rival can tie or beat the winner within the original FP32 rounding bounds |

`cross_history` returns **only** the 256 calibrated copy losses. It uses
16,384 IDs for lookup and checks the native trace fingerprint against the
last 4,096 IDs. Its other inputs are `y` and `target` from that short trace.
Older successors can lack native scores in the short dictionary. Wide
greedy choices and offer corrections require those scores.

Run generated CPU tests from `experiments/icml2027` with

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m unittest discover -s offer_trace/tests -v
```
