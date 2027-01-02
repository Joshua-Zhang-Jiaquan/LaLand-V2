# Calibrated copy on a frozen native trace

This CPU adapter compares [the calibrated continuation cache](../calibrated_cache/README.md)
with another reader on the same token predictions. The caller provides one
development document, its already computed native distribution including
the trained pointer, and a verified checkpoint identity. The adapter
checks token and column alignment. It does not load weights, score
free-running sequences or choose hyperparameters.

```python
from context_copy import evaluate, evaluate_with_counts

loss, hit = evaluate(x, r)
short_loss, short_hit, counts = evaluate_with_counts(x, r, history=4096)
```

Each result contains 256 FP64 negative log likelihoods in nats and 256
Boolean top-one hits. The optional `history` counts both the prompt and
these targets. Its default is the length of `x`, either 4,096 or 16,384
integer IDs. Passing 4,096 on a 16,384-ID trace retains the same native
scores and drops the oldest 12,288 IDs from both lookup indexes. To crop
the neural context as well, supply a new 4,096-ID trace on the same suffix.

## Required fields of `r`

| Field | Meaning |
|---|---|
| `fingerprint` | SHA-256 of `x` serialized as contiguous little-endian uint32 |
| `first`, `words` | First positions and IDs of distinct tokens in `x[:-1]`, in order of first occurrence |
| `nknown` | Number of columns whose first occurrence precedes each prediction |
| `dictionary` | 256 rows of FP32 native log probabilities in `words` order |
| `pred`, `high` | Native top ID and its FP64 log probability at each prediction |
| `y`, `target` | The final 256 IDs and their FP64 native log probabilities |

For every prediction, the adapter reads only columns already observed
in the native prefix. It forms the exact or short-key forecast before
consulting the next ID, then updates the weights from that ID and its
FP64 probability. It never uses the rounded dictionary for likelihood.
The cache starts fresh for each suffix.

Outside the sparse support all probabilities receive the same positive
multiplier. The native winner and the boosted IDs therefore suffice to
find an adjusted maximum. The original winner represents any native
tie, including when there are no votes. Adjusted ties among the
considered IDs go to the lowest ID.

`counts` reports `exact`, `short` and `empty` positions, summing to 256.
The separate `ambiguous` count flags possible changes in top-one choice
from rounding seen-token log probabilities to FP32. For each boosted
alternative we propagate the midpoints to adjacent FP32 values, capped
by the exact native maximum. A flag means a competitor could reach the
winner's lower bound. It need not correspond to an actual error.

From the experiment directory run the synthetic tests with

```bash
python -B -m unittest discover -s context_copy/tests -v
```

The tests use direct scans, dense vocabulary predictions and independent
high-precision likelihood products. They cover both lengths, lookup-only
cropping, unobserved words, changes to later targets, masked dictionary
columns, ties and trace mismatches.
