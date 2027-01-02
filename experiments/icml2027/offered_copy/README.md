# Reliability of previously offered IDs

The [registered comparison](DESIGN.md) asks whether a successor that
often appeared in earlier predictions deserves less weight after repeated
misses. The original [calibrated reader](../calibrated_cache/README.md)
sets the total copy mass. Two alternatives divide it among the same IDs.
One uses earlier hits alone. The other accounts for the probability the
original reader assigned to each earlier offer, including its native and
sparse terms. Both use the same unmodified calibration trajectory.

## Replay a suffix

Start a new state for each document and prompt view. Use the same prefix,
native scores and accepted IDs for all arms. The caller provides causal
indexes and a frozen native loss function including the trained pointer.

~~~python
from backoff_state import EMPTY
from offered_copy import State

state = State()
for _ in range(256):
    assert exact.position == shorter.position
    row = exact.lookup()
    group = EMPTY if row else shorter.lookup()
    prediction = state.predict(row, group, exact.position, native_nll)
    y = int(next(accepted_ids))
    losses, state = prediction.observe(y, native_nll(y))
    record(losses.original, losses.counts, losses.expected, len(prediction.offers))
    neural.append(y)
    exact.append(y)
    shorter.append(y)
~~~

For a stored prefix use `scores.__getitem__` as the callable and pass
the accepted ID's recorded native NLL to `observe`. All distinct positive
offers must have scores. Use the same native distribution for the accepted
ID even when its score was stored separately at higher precision. An
inconsistent value triggers an error. Missing candidate scores must never
be imputed from the outcome.

The three pre-acceptance distributions are `prediction.original`,
`prediction.counts` and `prediction.expected`. Each has `.base`, `.atoms`
and `.loss(id, native_nll)`. The native scores queried by `predict` are
used for history updates only after scoring. Unoffered IDs have identical
losses across arms. On a singleton step, all three forecasts coincide and
the observation still contributes to future predictions. Repeated
postings for one ID count as one opportunity.

## Bounds

There are at most four exact offers or twelve short offers across three
lists. A generated prefix in the tests attains twelve. The callable is
queried once per offered ID, in increasing ID order. The reference adds
no prefix scan, extra posting lookup, context matrix or neural pass. The
caller must supply the candidate scores, which can add projection cost
when the native path previously returned only the accepted ID's loss.

The Python implementation scans a bounded table of at most 256 entries
and keeps at most twelve pending records. For C retained IDs and K offers
the added work and temporary space are O(C + K) assuming ordinary hash
table costs. A packed layout with a 32-bit ID, 16-bit timestamp and two
FP64 counts per entry would need 5,632 bytes for the table. A 16-bit
entry count and 32-bit next position add six bytes. This estimate excludes
the original reader, token indexes, pending forecast, alignment and Python
object overhead. It is a logical bound for that layout. Decoder speed and
resident memory still require measurement.

## Generated checks

From `experiments/icml2027` run the standard-library tests.

~~~bash
python -BS -m unittest discover -s offered_copy/tests -v
~~~

The tests check the entire 256-step suffix against eager dense allocation
and the unmodified reader. They also cover repeated offers, exact and
short paths, clock order, native score consistency, empty steps and
deterministic eviction. No language modeling or latency claim follows
from these tests.
