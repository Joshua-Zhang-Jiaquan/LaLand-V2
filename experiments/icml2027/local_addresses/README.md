# Local semantic history with global word columns

This NumPy adapter keeps the global lexical shortlist in its original
62 slots while limiting the semantic reader to the last 4,096 positions
of a 16,384-position record. Both lengths include the same final 256
prediction targets. It can also operate on smaller generated examples.

~~~python
from local_addresses import mapping

a = mapping(full_ord, vocabulary, local=4096, n=256)
local_ids = a.select(ids)
full_mass = a.lift(local_mass)
~~~

`full_ord` is a one-dimensional int32 array of **global column indices**.
Columns must be contiguous from zero and ordered by first occurrence
through the penultimate position. The final value may be an earlier
column or −1 for a word outside that dictionary. It never creates a
column. The vocabulary size counts the observed global columns.

- `a.local_full` copies the crop in global coordinates. Compare these
  IDs with globally selected columns for lexical opportunity features.
- `a.ordinal` renumbers that crop by local first occurrence through the
  penultimate position. Its last entry is −1 if the final word has no
  earlier local occurrence, even when it is known in the global history.
- `a.width` counts local columns. The int32 array `a.words` maps them to
  global columns in local first-occurrence order. These arrays are
  contiguous, read-only snapshots.

For prediction j, global and local cutoffs are `len(full_ord) - n + j`
and `local - n + j`. Only first occurrences **strictly before** the
corresponding cutoff are eligible.

- `a.select(ids)` takes an n × 62 int32 matrix. Each row must use
  distinct globally visible IDs and −1 for unused slots. A globally
  valid ID absent from the local prefix maps to −1. Slots stay in place,
  including holes in the middle. Use the result with `a.ordinal` and
  `a.width` for local semantic partitioning.
- `a.lift(local_mass)` accepts n × `a.width` FP64 probabilities. Each
  row must be finite, nonnegative and normalized within 2 × 10⁻¹¹.
  Invisible columns must be exactly zero. The scatter returns a new
  n × `vocabulary` FP64 matrix with unchanged masses and zeros outside
  the local support. There is no renormalization.

The complete dictionaries describe storage for an offline batch.
Their final sizes and future entries must never become query features.
The caller must supply causal hidden states, scores and selections from
the same record. The adapter checks support and ordering. It cannot
detect a future-dependent score on a valid column.

## Generated tests

Run from `experiments/icml2027` on a single CPU thread.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -B -m unittest discover -s local_addresses/tests -v
~~~

The tests replace each current target and all future tokens together,
rebuild both dictionaries and compare against a direct visible-prefix
oracle. They check slot preservation, exact scatter, first-occurrence
boundaries, final-only words, duplicate and invalid selections, tiny
examples and the maximum number of columns at the default lengths.
They use no model, private reader code or development records.
