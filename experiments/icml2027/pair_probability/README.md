# Paired lexical features and next-token probability

[Measured comparisons](TABLES.md) · [Aggregate evidence](result.json)

Two independent CPU executions produced the same bytes. Regenerate the report
with the standard library from `experiments/icml2027`.

```bash
python -BS -m pair_probability.table pair_probability/result.json \
  --sha256 537c617fbb048aa9b9e805e5bec7b4cef566f001ec65b7a3c7545414a0ab93f8
```

The [registered design](DESIGN.md) fixes one generated-only pass per head.
From `experiments/icml2027` run the tests and capture separately.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -BS -m unittest discover -s pair_probability/tests
python -B -m pair_probability
```

The second command prints aggregate JSON. It requires the CPU PyTorch
dependencies of [pair_access](../pair_access/lookup.py) to exercise the
native lexical selector. This is the only part that uses PyTorch. No model
weights are loaded. Questions come from the registered generators.
The scorer receives the two selected pages, including any missed retrievals.
It has no access to question indices, source positions or expected addresses.

Read `panels.binding.contrasts.add_minus_aligned` first. Its mean in nats
compares both heads on the same 12 original layouts. Positive favors aligned
features. Each sign counts one layout, covering four archive assignments and
four questions. The two-record panels instead count 24 quartets each. These
panels reuse development cases. The matched transfer views share 12 fresh
layouts, so their rows provide no independent replication across views.

The `scores` table for each panel includes 96-way NLL, the geometric mean
probability of the observed token, greedy accuracy, complete groups,
strict signs between the two frequent labels and absolute near-ties.
A near-tie can count as strict under an arbitrarily small nonzero margin.
The shifted and cross heads are separately fitted controls. A high ranking
can coexist with low probability. Unseen IDs never occur during fitting,
so every coefficient involving either new ID remains at its initial zero.

The `fitting` section reports four fits, their final parameter digests and
counts of allocated coordinates and FP64 scalars including intercepts.
The lexical lookup is shared by all heads. Each `work` record counts actual
feature visits and the sum of distinct active coordinates per forward,
including unseen coordinates. A repeated key incurs one coefficient lookup.
A missing coefficient contributes zero. Visits ignore the separate costs of
retrieval, sorting, 96-way reductions and the SGD updates. Matching examples
and step size does not control feature norm, capacity or inference cost.

Use the result as a diagnostic of information accessible through selected
pages under this template. Success on familiar token pairs can arise through
memorization. The experiment provides no evidence about natural text,
trained neural inference, long-context scaling or hardware throughput.
