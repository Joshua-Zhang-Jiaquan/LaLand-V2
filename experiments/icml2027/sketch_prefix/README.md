# Can a suffix change an earlier forecast?

[Bounded address protocol](../sketch_trial/DESIGN.md) · [Causal index](../sketch_index/README.md) · [One-column-at-a-time controls](../sketch_clock/README.md)

Run this check after freezing all fitted coefficients and before releasing the
primary results. It tests whether any of the four predictors depends on the
answer, including indirectly through dictionary size or ragged row lengths.

Keep the first 16,128 words and the 256 supplied predictions in their
registered order. For each of the 64 familiar development documents separately
change the accepted word at offsets 0, 1, 31, 32, 125, 254 and 255. Pick the
first already accepted ID different from it. Overwrite the suffix with that ID,
eliminate every indexed word that first appears at the pivot or later, and
replace later neural inputs and native distributions by the last available
pre-emission row. This is a reader isolation check. It does not evaluate a
new decoder trajectory. Neither call to the reader has access to labels
or their log probabilities.

Require exact offsets, candidate IDs, native scores, features, representatives,
counts, reserved words and greedy predictions through the altered position.
Require at most 2 × 10⁻¹² absolute deviation for every listed probability,
logit correction, scale, residual, log normalizer and numerical adjustment.
Any failure blocks the primary result until explained. Rows are counted
again for overlapping prefixes. They are not additional outcome samples.

~~~python
from sketch_prefix import audit

report = audit(words, states, native_trace, transform, weights)
~~~

From `experiments/icml2027`, run the generated checks on one CPU thread.

~~~sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B -m unittest discover -s sketch_prefix/tests -v
~~~

A positive control perturbs the first logit correction at offset 31 by
10⁻⁵. A comparison through position 30 must pass and the next one must fail.
An unchanged forecast here cannot prove that the upstream neural states
themselves were causal. That requires the separate decoder prefix controls.
