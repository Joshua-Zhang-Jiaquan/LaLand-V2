# First occurrences and probability feedback

[Protocol](DESIGN.md) · [State update](pool.py) · [Unseen mass](conditional.py) · [Negative control](control.py) · [Paired statistics](report.py)

The frozen S reader retrieves earlier words and includes 15 native
candidates. A word missing from the prefix can still be among those
15. A second update can alter the total probability assigned to new
words, the relative scores of the alternatives or both. This
experiment tests those changes while keeping the underlying neural
model and its 16K history fixed.

## Development result

[All 72 paired comparisons](TABLES.md) · [Aggregate and replay checks](result.json)

**Refreshing the probabilities changed the total assigned to new
tokens. The choice among new tokens showed no clear improvement.**
The 64 familiar F2 histories included 1,240 first occurrences among
16,384 target IDs. Each first occurrence is new to its own visible
prefix. This definition concerns token IDs and does not imply a new
word, entity or concept in the training data.

The same two-update head can reuse its original pooled vector (B)
or rebuild it using intermediate probabilities (U). Positive values
below mean that U reduced loss. The intervals cover the registered
family of 72 effects on this panel.

| B minus U, nats per first occurrence | Gain | Joint 95% interval |
|---|---:|---:|
| Full loss, 16K lookup | +0.230209 | [+0.206790, +0.253628] |
| Probability of the unseen group, 16K | +0.232302 | [+0.211580, +0.253025] |
| Correct ID within that group, 16K | −0.002093 | [−0.008470, +0.004283] |
| Full loss, change from 4K to 16K | +0.011474 | [+0.004875, +0.018073] |
| Group loss, change from 4K to 16K | +0.011647 | [+0.005104, +0.018189] |
| Conditional loss, change from 4K to 16K | −0.000172 | [−0.001466, +0.001122] |

The last row is the primary contrast. Neither it nor the three
other conditional comparisons cleared the 0.010-nat criterion.
Neural history was always 16K. Only the external list construction
saw a crop. The group score here is measured on first occurrences
only. A lower group loss on those cases does not establish better
calibration across all tokens.

### Why the comparison matters

B intentionally withholds the refresh that U learned to use.
A separately fitted fixed-pool reader F is a stronger control.
U improved overall loss over F by 0.005638 nats per target, yet
it had **higher** loss on first occurrences by 0.024500
[0.007151, 0.041850]. Almost all of that deficit was in the
group term. At 16K, U correctly predicted 74 first occurrences,
F predicted 72 and the separately fitted one-update reader O
predicted 75. Hit counts are descriptive. These results give no
reason to add another update specifically for identifying new IDs.

### Audit

Both reductions matched. The independent calculation reproduced
all 432 estimates and interval endpoints within 1.2 × 10⁻¹⁶.
The verification covered 70 suffix edits, 98,700 forecast checks
and all 64 histories on replay. No residual estimate required a
clamp. The largest first-occurrence loss sensitivity was below
1.50 × 10⁻⁶ nats and no decision was within four times that
amount of its boundary. The negative control agreed to within
3.6 × 10⁻¹⁵ nats across the three fixed-coefficient memory reads.

The first execution stopped after recording one document. A closing
check intended for fitting rejected the evaluation reader after its
authorized use. The corrected driver checks fitting isolation before
loading development data, then verifies the evaluation reader and
unchanged source and input digests. The new run reproduced the first
arrays byte for byte before continuing. No case was dropped.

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
