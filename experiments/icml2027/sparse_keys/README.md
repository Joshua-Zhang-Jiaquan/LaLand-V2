# Refining selected event scores with a second read

[Design and criteria](DESIGN.md) · [Implementation](route.py) · [Work accounting](BUDGET.md) · [Verification oracle](oracle.py) · [Paired statistics](report.py)

Each prediction in S uses 983,040 key-byte lookups. A complete scan
of all M codes needs 1,966,080. First score every earlier event using
its leading 64 bytes. Read the remaining 96 bytes of the 2,048 events
with the largest scores. Replace only their partial scores, then call
the original reader. The revision may raise or lower a score.

Fixed spacing and recency spend the same number of lookups without
ranking the coarse scores. Using the leading 80 bytes of every key
needs fewer tables. The H control can reduce stored data as well.
Only a matched quality comparison can tell whether selection helps.
Ranking can consume more time than the lookups save.

## Example

Use the [frozen M archive](../rate_archive/README.md). The store holds
only older events. The most recent block and supplied targets are
outside it. For multiple controls, start each from the same closed
archive and release its temporary copy before the next control.

```python
from sparse_keys import Reader, select

old = select(m_archive, "S")
reader = Reader(context, parent, recent, old, matrices)
row, ids, distribution, probabilities = reader.build(profiles)
opportunities = reader.evidence(ids, mode, bundle)
```

## Checks

From `experiments/icml2027` in the original CPU environment run

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m pytest --import-mode=importlib -p no:cacheprovider -q \
  sparse_keys/tests rate_archive/tests dot_code/tests
python -B -m sparse_keys.budget | cmp - sparse_keys/BUDGET.md
```

The generated checks cover memory access, ties, exact rounding of
incremental scores, chronology, rejected data types, cost accounting
and simultaneous comparisons. To audit a real replay, compare each
of the seven earlier score matrices with `oracle.check` and the same
three `oracle.prefixes` on history zero. Only the audit constructs
the full read. Check all local entries separately.

A complete run requires the earlier study's authorized histories,
frozen M book, reader and paired forecasts. Keep them private.
Replay the seven edits, then the 64 original histories. For each path
retain the full causal forecast through the changed position for
comparison and reduce unedited histories in the original order.
Use `report.summarize(loss, hit, membership)` with the earlier shape
of 64 by 256, followed by `report.render`. Include all reference
paths. Recheck aggregate values, intervals and membership using an
independent reduction before releasing any measurements.
