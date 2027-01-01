# How much more matrix work does a second state update require?

[Generated workload](TABLES.md) · [Student](../state_loop/model.py) ·
[Replay assumptions](../width_work/README.md) · [Tiny counts](tiny.json)

Compare the one- and two-step [predictive readers](../state_loop/README.md)
on the same generated D2 geometry. P starts at zero. D starts with
stateless Gaussian noise. Both reuse a single fixed condition and one
set of parameters for either one or two calls. This differs from the
[fourth-round readers](../cycle_four/README.md), which adjust the query of
a single transition. The comparison is analytical. It cannot identify
a benefit of an extra transition or a measured speedup.

## What is counted

Use [the existing matrix convention](../training/execution.py) and
[flat one-query baseline](../width_work/__init__.py). Each conventional
matrix multiply-accumulate counts as two FLOPs. The candidate keeps every active label and the same parameters.
It drops inner and outer checkpoint replay. Each 4,096-position segment still runs twice, once
for prediction and once during backward. The native estimate assumes
the earlier nonreentrant early-stop pattern. One in sixteen segments
skips outer replay, including the last in each group. A different
checkpoint implementation could change this estimate.

* A [cell](../architecture/refinement.py) of width w uses 11w² matrix
  weights in its six projections. Two slot contractions add another
  4w² FLOPs per position. This gives 26w² forward FLOPs per position.
  One two-input clock projection adds 4w FLOPs per segment per call,
  including on the first step. Its fixed input requires only a weight
  derivative. Other cell matrices have both derivatives. The condition
  requires a gradient even when the initial state is fixed.
* The frozen teacher [extracts the clean prefix features](../architecture/network.py)
  once per row. Include its input projection and 20 clean layers with no
  gradient. Projecting a detached 640-channel teacher into a 160-channel
  target occurs inside the segment on each visit. This operation has
  no derivative and never runs at inference.
* There are 12 fully scored rows and four linked rows with 64 labels
  each. Every linked run falls inside the last 4,096 positions. It
  contributes no extra labels to an outer replay. Counts of omitted
  empty derivative matrices are irrelevant to the multiply-accumulate
  total because their reduction dimension is zero. They can still cost
  time and memory. See the [generated geometry](../generated_step/ROWS.md).
* The counts include the padded fused-attention rectangle using the
  original hardware convention. Row-specific counts exclude all collective
  operations. The excess matrix work on a two-plain rank does not predict
  how long that rank waits or which rank determines update time.

## Reproduction

From the experiment directory, use the training environment on a single CPU thread.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../..:$PYTHONPATH"
python -BS -m predictive_work | cmp - predictive_work/TABLES.md
python -BS -m unittest discover -s predictive_work/tests -q
python -B -m predictive_work.probe | cmp - predictive_work/tiny.json
```

The [tiny replay](probe.py) uses the earlier generated 288-position
fixture, including a 32-position final cut. It counts only ATen mm and
bmm with the [CPU observer](../stream_c4/audit.py). The observer skips
fused attention and forward addmm. The derivative still includes their
recorded mm calls. Native and candidate predictions and gradients must
match on both row types, separately for all four students. These tests
exercise neither an H100 implementation nor the timing protocol.
