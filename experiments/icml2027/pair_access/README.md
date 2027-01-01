# Can a shallow predictor use the retrieved pair?

[Registered design](DESIGN.md) · [Two records](../equality_probe/DESIGN.md) · [Competing records](../equality_probe/BINDING.md)

## What changed the answer

[Complete results](TABLES.md) · [Aggregate](result.json) · [Neural controls](../page_comparison/TABLES.md)

Both vocabulary heads using aligned raw token pairs answered 192/192 four-record questions, including all 12 layouts. The offset-specific additive readout and the shifted pair readout each scored 96/192. Neither strictly preferred the correct answer over its alternative on any question. Changing just one queried name changed every aligned prediction. Changing both preserved every prediction.

This control can fit the four observed binary value combinations in one full-batch update. It bypasses the trained model. The paired readout scored 3.060 nats per answer, while an additive readout sharing information across offsets scored 0.734. Better ranking here can coexist with much weaker probability estimates. The next step is to measure access in learned representations before and after page pooling.

Two captures using the original CPU selector agreed byte for byte. To check the table from the aggregate, use

```sh
python -BS -m pair_access.table pair_access/result.json \
  --sha256 56e37c5ae10e354f42188421403e74e16c783df5fa778f5b5990f7f35d329856 | cmp - pair_access/TABLES.md
```

This checks how much information is accessible through the selected raw pages.
The lexical selector uses the tiny P2 configuration without instantiating a
neural network. A sparse linear vocabulary head sees the two selected pages.
It has no learned writer or recurrent state. Memorizing four binary
combinations in a fixed record format can solve this calibration.

## Reproduce

Run from the ICML experiment directory. The tests use only the Python
standard library and small artificial cases. The full diagnostic uses the
existing CPU PyTorch lookup and prints one aggregate JSON object to stdout.

~~~sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -BS -m unittest discover -s pair_access/tests -v
python -B -m pair_access
~~~

## Interfaces and accounting

- `lookup.checked(prefixes, audit=False)` accepts a tuple of four complete
  byte prefixes ending at the query. It checks native ordered addresses against
  a chronological scan on each row. Seven quartets also compare each read with
  two parallel lookups including different dummy blocks, singleton execution,
  reversed row order and disabled selection. Identical inputs to each
  deterministic head imply identical logits.
- `fit(mode, examples)` consumes pairs of selected pages and training labels.
  Its return value accepts one pair of pages and produces 96 logits. Each
  observed training feature stores a sparse histogram over all target IDs.
  The gradient formula includes the initial uniform probability on every ID.
  With additive features, both fitting and scoring use half weight per page.
- `stats.summarize(groups, binding=...)` expects four vocabulary vectors in
  canonical assignment order per question. Each group has one question at
  either two-record length or four questions at four records. `complete`
  requires all greedy answers in the group. `complete_strict` requires the
  correct logit to exceed the other binary logit on every row. A third token
  can still win the full-vocabulary decision.
- The report gives `both_pages` before any masks. No row is dropped.
  The binding counts `fixed_question` and `fixed_archive` each cover
  48 sets of four. The corresponding name-change comparisons have 192
  single-change edges and 96 double-change edges across the 12 layouts.
  These edges overlap. Neither edge nor row counts represent independent trials.

The matched budget covers examples and one full-batch update. Parameter
counts, active coordinates and operation counts can differ. The output
gives no time or memory comparison with the students. A uniform output when
a page is hidden in the pair head follows from its feature definition.
