# Credit gained 228 correct predictions over the frozen contextual reader

[Four trained readers](../../../../results/icml2027/cycle-four/relay9-25344/README.md) · [All 12 pairs](TABLES.md) · [Aggregate](summary.json) · [Protocol](../DESIGN.md) · [Early comparison](../step-2048/README.md)

At step 25,344 every trained reader improved on the frozen contextual
reader in greedy accuracy. None improved on its observed loss of 2.640240.
For Follow and Credit the simultaneous loss intervals include zero.
The individual loss intervals exclude zero. Use the simultaneous family
when comparing across the readers.

![All four trained readers improve top-choice accuracy. Loss reduction estimates are negative. Follow and Credit have simultaneous loss intervals spanning zero.](changes.svg)

| Trained reader vs frozen contextual | Net hits | Accuracy change in points [joint 95%] | Loss reduction in nats [joint 95%] |
|---|---:|---:|---:|
| Plain | +129 | +0.7874 [0.2374, 1.3373] | −0.039774 [−0.059348, −0.020199] |
| Confidence | +185 | +1.1292 [0.5676, 1.6907] | −0.022800 [−0.040856, −0.004743] |
| Follow | +190 | +1.1597 [0.6244, 1.6950] | −0.017227 [−0.036122, 0.001667] |
| Credit | +228 | +1.3916 [0.8447, 1.9385] | −0.017944 [−0.036439, 0.000550] |

Positive entries favor the trained reader. Loss measures the probability
assigned to the accepted word. Accuracy checks only which word ranks
first. More correct first choices can coexist with higher average loss.
Document averages alone cannot tell us whether a few confident errors
explain the difference.

Credit improved accuracy on 50 of 64 histories, tied on two and fell on
12. Its mean accuracy change was positive in each domain. Its mean loss
improved only in math. The full table includes the separate fitted
alternative and calibrated copy. Against calibrated copy, Credit reduced
loss by 0.382776 nats [0.325054, 0.440498], with a win on every document.

## Interpretation

Both Follow and Credit are useful controls. Keep the full contextual
reader as a language loss reference. The [fixed probability blend](../../query_blend/README.md)
uses an earlier transferred head and frozen F2. It is a different system
and does not enter this interval family. A matched cost or mechanism
claim requires another comparison.

Each cut uses the same 64 development histories, 256 suffix targets
per history. The trained readers have seen additional training positions
with the pointer, reader and backbone optimized together. The frozen
comparators use the original F2 weights at step 11,778 and different
training budgets. The first native forecasts already differ slightly
between implementations. GPU minus CPU mean loss was +0.000174 nats,
with mean absolute difference 0.001435 and maximum absolute difference
0.004365 by document. The mean accuracy difference was +0.0488 points.
No correction was subtracted from the outcomes. These are comparisons
of systems on a reused 16K panel under one training seed.

## Verification

Recreate the [paired figure](changes.svg) entirely from the pinned
aggregate. The [generator](../endpoint_figure.py) checks both families
of 12 comparisons. It requires only the Python standard library.

~~~bash
cd experiments/icml2027/relay_pair
python -I -B endpoint_figure.py --check
python -I -B tests/test_endpoint_figure.py
~~~

Use `--write` to regenerate the SVG.

The [ingest code](../ingest.py) checks the original manifest, checkpoint,
step 2,048 aggregate, all history and suffix bytes, domain order and
frozen predictions. It uses the second external read at the registered
common endpoint, irrespective of any earlier better checkpoint.
The screen reports document summaries. Net extra hits cannot be
decomposed into individual corrections and regressions here.

With the authorized private source directories, run from
`experiments/icml2027` and supply a fresh output location.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m relay_pair.ingest "$SCREEN" "$FROZEN" 25344 "$OUT"
cmp "$OUT/summary.json" relay_pair/step-25344/summary.json
cmp "$OUT/TABLES.md" relay_pair/step-25344/TABLES.md
~~~

Two reductions produced identical bytes. A separate calculation using
resampling frequencies reproduced the 12 loss and 12 accuracy intervals
to within 3e−16. SHA-256 for the aggregate is
`5287cf457e3345f535cf11d3e62847bb363b4a8bcafd52cd0e73e7d79d77d527`.
