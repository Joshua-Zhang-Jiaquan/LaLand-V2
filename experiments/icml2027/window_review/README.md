# S35 window reach and causal alignment

This is a source audit of the 200M S35 control at `df2ae22`. Its 28 layers can
connect every earlier token to a prediction at 16K. The frozen model has **no
path from the changed span to any answer on the 524K development probes**.
This follows from the window and the placement rules alone. No cases, weights
or evaluation outputs enter the calculation.

## Where information can travel

In [the layer](../controls/network.py#L53) the residual skips, feed-forward
network, normalization and projections are local to a token. Rotation uses
the absolute index. Each attention edge reaches back at most 1,023 indices,
since the current token takes one of 1,024 slots. After layer L the possible
input indices for clean state i are exactly
`[max(0, i - L × 1023), i]`. The induction takes the union of the preceding
layer's intervals over all visible keys. The skip edge preserves the same
index. Taking the oldest key at every layer attains the left endpoint away
from the boundary.

[The AR shift](../controls/network.py#L118) uses state `z - 1` for label
`z`, or a fixed prior at zero. The first label of an append uses the previous
final state. The maximum hidden displacement is 28,644 and a prediction can
depend on at most **28,645 prior IDs**. For the final 256 labels at span n,
the earliest possible input is `max(0, n - 28901)` using zero-based indices.
The [ordinary development comparison](../evaluation/controls.py#L158)
uses 4K and 16K even at later stages. Reachability cannot establish use of
the extra context, explain a loss difference with dense attention, or
account for failed retrieval within 16K.

## Development and distance limits

In [development](../../hl-block200/evaluate.py#L55) and the
[depth design](../evaluation/long_context.py#L124), the changed span ends
at `p + 11`. The first prediction is at `n - 32`, so the nearest altered ID
is `gap + 9` positions behind that prediction. The full span can reach it
through gap 28,625 and some part can reach it through gap 28,636. Beyond
that, intact and removed logits coincide given the same positions, fixed
weights, finite deterministic arithmetic and matched grouping. Greedy
continuations then agree by induction. Both arms have the same target, so
their exact scores cancel even if both succeed.

| Span | Maximum net per language out of 20 | Mixed depth bin | Fully unreachable bins |
|---:|---:|---:|---:|
| 16,384 | 20 | none | none |
| 65,536 | 8 | 4 | 5–9 |
| 131,072 | 4 | 2 | 3–9 |
| 262,144 | 2 | 1 | 2–9 |
| 524,288 | 0 | 0 | 1–9 |

The net ceiling counts reachable development placements. The other columns
enumerate possible aligned starts in the separate ten-bin depth design,
where bin = `floor(10 × gap / n)`. A mixed bin has starts on both sides of
the limit. The [control gate](../evaluation/controls.py#L293) requires net
at least two in each language. At 262K both reachable placements in each
language would have to contribute +1. At 524K all development gaps exceed
262,144, making the gate impossible for this geometry. The conclusion is
specific to this paired intervention. Raw accuracy, later updates, different
queries and indirect relays through newly generated tokens require separate
analysis. No selection or gate is changed here.

## Cache, packing and labels

- [Cached attention](../controls/attention.py#L23) retains up to 1,023
  contiguous prior keys and values per layer. Through 1,024 total keys the
  equal-length triangle, lower-right cached triangle and single-query
  all-visible case give the same absolute support as a full pass.
- For longer inputs let `a` be the append offset and `r` the retained length.
  Left padding is `1023 - r`. Tile t begins its 1,151 keys at
  `a + 128t - 1023`. Query j in that tile selects columns `[j, j + 1023]`
  excluding negative absolute indices. Its last selected index is exactly
  `a + 128t + j`. Live queries cannot see right padding. Padded outputs are
  discarded. The certificate compares every live row with an absolute-index
  bitset for the listed packed, fragmented and cached schedules.
- The [packed step](../training/train.py#L101) places three ordinary rows
  and one linked row on each of eight ranks via
  [placements](../training/objective.py#L59). At 16K, ten query heads and
  two KV heads, each rank has 128 tiles per row. Two tiles per group give
  64 attention calls per layer per forward pass. Q, K, V and masks share
  the same flattened batch and tile order. Each row stays independent.
- [AR weights](../architecture/decoder.py#L13) select ordinary labels or
  linked answer labels. [Training](../controls/network.py#L248) selects
  shifted features after attention and rejects auxiliary targets.
  [Suffix evaluation](../evaluation/controls.py#L24) commits the clean
  prefix and uses the same shift. [Linked exact](../evaluation/controls.py#L315)
  uses generated answer prefixes. Linked NLL conditions on earlier correct
  answer IDs. No same-label or future read appears in these paths.

## Reproduction

From the repository root, the first two Python commands require only the
standard library. The certificate rejects changes to the listed source files
until the assumptions are reviewed. The final command also runs generated
CPU tensor tests with the project dependencies.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -S -m window_review.certificate
python -B -S -m unittest window_review.tests.test_geometry
python -B -m pytest --import-mode=importlib -q -p no:cacheprovider experiments/icml2027/window_review/tests
```

The [existing controls tests](../controls/tests/test_controls.py) compare
small attention outputs to an explicit reference. The added tests inspect
the actual 16K packing with scalar ID sentinels in place of SDPA arithmetic,
then use a 28-layer small-window CPU model to exercise the last reachable
prediction, future edits, cached suffix scoring and regrouped training loss.
The scope excludes corpus overlap, numerical equivalence of GPU kernels,
gradient checks and measurements of learned context use.
