# Compressing the teacher onto an existing candidate list

[Prespecified comparisons](DESIGN.md) · [Probability construction](__init__.py) · [Prefix alignment](align.py) · [Paired inference](report.py)

This diagnostic asks whether a better assignment of probabilities can
close the gap to a more expensive contextual reader. It uses the full
teacher at prediction time. The next token enters only the separate
observation step. There is no change to training or deployment.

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
