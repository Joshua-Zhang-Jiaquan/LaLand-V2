# Compressing the teacher onto an existing candidate list

[Prespecified comparisons](DESIGN.md) · [Probability construction](__init__.py) · [Prefix alignment](align.py) · [Paired inference](report.py)

This diagnostic asks whether a better assignment of probabilities can
close the gap to a more expensive contextual reader. It uses the full
teacher at prediction time. The next token enters only the separate
observation step. There is no change to training or deployment.

## Development result

[All 32 comparisons](TABLES.md) · [Aggregate measurements](result.json) · [Earlier membership check](../repeat_support/README.md)

**Improve how the single-search reader scores the words it already
finds.** Giving that reader the contextual teacher's relative scores on
its repeated candidates closed 61.60% of its gap to the teacher on
these 64 histories. Computing those scores still requires the full
teacher. A learned, low-cost replacement has yet to achieve this result.

| S proposal list on the same 16,384 targets | Nats per target |
|---|---:|
| Actual one-search reader S | 2.963880 |
| Constrain the teacher to the repeated list, with a ±12 limit (C) | 2.764507 |
| Remove the ±12 limit (J) | 2.758836 |
| Also separate unlisted repeats from unseen words (Split) | 2.737655 |
| Unrestricted contextual teacher X | 2.640240 |

C recovered 0.199373 nats, leaving 0.124267. The difference of
0.075106 had a simultaneous 95% interval of [0.034422, 0.115791].
This met the scoring criterion in each semantic search variant when
assessed over all four domains. For the lexical search alone the
difference remained unresolved. All four variants missed the
approximate retention criterion.

The S list explicitly covered 12,914 of 15,144 repeated targets.
Splitting the two residual pools recovered another 0.021180 nats
after removing the clipping limit. The remaining 0.097416 comprised
0.094491 on repeats and 0.002925 on unseen words, both divided by
all targets. Unlisted repeats remain a meaningful source of loss.

An independent calculation replayed 20,000 domain-stratified draws.
The largest absolute discrepancy in the means and interval limits
was below 2 × 10⁻¹⁶. Two complete reductions reproduced identical
aggregate bytes. The ratio above is descriptive and uses the unrounded
S, C and X means. All these observations reuse development data.

### Check the public summary

From `experiments/icml2027`, recompute the table and check counts.
Replay of the underlying predictions requires the private histories.

~~~sh
python -B - <<'PY'
from pathlib import Path
import json
from list_projection import report
d=Path("list_projection")
r=json.loads((d/"result.json").read_text())
s=r["comparison"]
report.validate(s)
assert report.render(s)==(d/"TABLES.md").read_text()
assert all(v["total"]["count"]==16384 and v["repeat"]["count"]==15144
           and v["unseen"]["count"]==1240 for v in s["groups"]["pooled"].values())
assert len(s["effects"])==32 and s["primary"]=="S"
print(s["decisions"])
PY
~~~

## Inputs and reproduction

Use NumPy on one numerical thread. Run the generated tests from
`experiments/icml2027`.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH=. python -B -m unittest discover -s list_projection/tests
~~~

The caller authenticates the original 64 histories and all upstream
forecasts, including the native and teacher probability tables, proposal
lists, input order and targets. For a single history use the following
sequence. The projection functions never receive observations.

~~~python
from list_projection import project
from list_projection.align import assemble, repeated_list

# Each probability table has 256 rows, one per prefix.
p, q, p_new, q_new = assemble(
    trace["dictionary"], trace["nknown"], unseen_mass,
    teacher.words, teacher.posterior, teacher.reserve,
)
listed = repeated_list(trace["words"], trace["nknown"], batch.ptr, batch.words)
forecast = project(p, q, p_new, q_new, listed)
nll = forecast.observe(target_ordinals, -trace["target"])
~~~

The native dictionary uses first-seen order and negative infinity in
inaccessible columns. Use binary64 on the available native scores.
Teacher slots are dictionary ordinals. Its first and last posterior
columns hold unseen and unlisted known mass respectively. A negative
slot denotes padding. The reserve table allocates the latter pool
across individual words. In the bounded batch, `ptr` gives row offsets
and `words` gives vocabulary IDs. A known target uses its prefix ordinal.
Use −1 for an unseen target.

Check the original candidates, target repetition flags, frozen losses
and hits independently. Check J and Split against X on all explicitly
listed repeat hits. Accumulate all reader losses and the repeated flags
in interleaved domain order. The next calculation uses aligned
64 × 256 binary64 losses, one for each of X, L, S, F, R and the twelve
additional paths with suffixes `_J`, `_split` and `_C`. Verify 15,144
repeat targets and 1,240 unseen targets in the real panel.

~~~python
from list_projection.report import summarize, render

comparison = summarize(loss, repeated)
print(render(comparison))
~~~

The report contains only group statistics. Retain inputs, individual
forecasts and per-document records in the private store.
