# First occurrences and probability feedback

[Protocol](DESIGN.md) · [State update](pool.py) · [Unseen mass](conditional.py) · [Negative control](control.py) · [Paired statistics](report.py)

The frozen S reader retrieves earlier words and includes 15 native
candidates. A word missing from the prefix can still be among those
15. A second update can alter the total probability assigned to new
words, the relative scores of the alternatives or both. This
experiment tests those changes while keeping the underlying neural
model and its 16K history fixed.

## Reproduction

Run the [original competition study](../competition/README.md) and
the [linear memory study](../prefix_ridge/README.md) first. Preserve
their input, projection, parameter and score bindings. Use the same
accepted IDs, pre-emission states and native trace from the earlier
full-width experiment. The missing array contains the 256 native
unseen totals from the full-history trace.

~~~python
import unseen_pool
from unseen_pool import control, report

run = unseen_pool.build(words, states, trace, missing, transform,
                        theta, once, fixed, update)
loss, hit, group, first, radius = run.observe(words, trace)
null = control.check(words, trace, missing, prepared, predictions, run)
~~~

Here theta is the S correction. The remaining three arrays are the O, F
and U parameters. Prepared inputs and predictions for the negative
control come from the matching full-width linear-memory experiment.
The forecast builder does not read the target scores. Recreate the
input changes using [the existing mutations](../sketch_prefix/__init__.py).
After the cutoff, copy the unseen mass from the cutoff row along with
the corresponding repeated native likelihoods. Use `unseen_pool.invariant`
to check the unchanged predictive prefix.

For each pair of external width and method stack the 64 loss, hit and
group arrays in original interleaved order. The group array is zero
outside first mentions. Stack the Boolean first-occurrence masks
separately. Keep sensitivity radii for the additional error check.

~~~python
panel = report.summarize(losses, hits, groups, first_masks)
print(report.render(panel), end="")
~~~

## Generated checks

~~~sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -W error -m unittest discover -s unseen_pool/tests -v
~~~

A small enumerated vocabulary checks all probability terms. In a
separate case, rounding left a positive estimated residual even when
all new IDs were listed. The sensitivity interval includes zero on
all 31 such rows. Additional tests cover the native tie rule, empty
samples, altered suffixes and the negative control. These tests do
not measure trained quality.
