# Paired Relay9 support

After freezing both sets of predictions, call the following from `experiments/icml2027` with NumPy available.

```python
from query_support import document, summarize, render

rows = [document(x, single, intact) for x, single, intact in aligned_histories]
report = summarize(rows)
markdown = render(report)
```

Provide 64 aligned 16K histories. Each `x` is a nonnegative int32 or int64 vector of length 16,384. Each reader supplies a tuple of int64 positions, int64 word IDs and a Boolean validity mask, all shaped `(256, K)`. Padding is ignored. For zero-based row `j`, valid positions must be unique, nonempty, strictly before `16128+j` and paired with the IDs at those positions. Multiple positions can contain the same word.

Only aggregate counts leave `document`. Publish the pooled summary. The caller must verify document order, reader identity and the absence of future-dependent selection. The diagnostic checks retrieved entries against the prefix. It cannot authenticate how they were chosen.

Overlap is computed separately per query before summing intersections and denominators. Each target contributes at most one coverage event per reader. A switch is distant-only when every retrieved match on the covering side lies more than 4,096 tokens back. A target may also have an unselected nearer occurrence. The split describes retrieved support after scoring.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B -m unittest discover -s query_support/tests -v
```
