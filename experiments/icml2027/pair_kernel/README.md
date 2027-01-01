# Collision statistics on two retrieved pages

[Results on both sets of layouts](TABLES.md) · [Full scores](result.json)

Two CPU fits under different Python hash seeds gave identical output. The
centered statistic ranked 122/192 correct answers first both with unseen
values and with split positions on new layouts. The decisions coincide by
design. The loss increased relative to the intercept-only classifier.
Neither set of layouts passed the registered screen.

Regenerate the table from `experiments/icml2027`.

```bash
python -BS -m pair_kernel.table pair_kernel/result.json \
  --sha256 8f9b4aa4825fa504660d7dae602214da0f1f50b09d654ae43011169ca4e8f251
```

Read the [registered design](DESIGN.md) before interpreting any scores.
From `experiments/icml2027` run the following with Python 3.11.

```bash
python -BS -m unittest discover -s pair_kernel/tests
python -BS -m pair_kernel \
  --design 90d070648434422d09821f42441c98fb2600de2a402b48e79236877ee94dd880 \
  --parent 537c617fbb048aa9b9e805e5bec7b4cef566f001ec65b7a3c7545414a0ab93f8
```

Both commands use only the standard library. The second writes one JSON
aggregate to stdout. It requires the local published
[parent aggregate](../pair_probability/result.json). It uses the
chronological lexical reference on the same generated prefixes and checks
the four earlier heads against their original final digests, feature work,
scores and input inventories. The new namespace has no native-selector
measurement. No neural weights are loaded.

## Reading the aggregate

* `replica` contains 12 new layouts with five matched views. `reused`
  contains the corresponding views from earlier development and the
  original four-record and two-record panels.
* `scores` includes mean NLL in nats, the geometric mean probability of
  the observed answer, top-one correctness over 96 IDs, strict target
  margins over the other answer and groups with every prediction correct.
  A small positive margin may also count as a near tie. Each four-record
  layout contributes 16 equally weighted questions and assignments.
* `gains` gives comparator minus centered NLL, with positive, negative
  and tied counts over whole layouts or two-record quartets. A positive
  number favors the centered scalar.
* `decisions.replica` is the primary screen. Each challenge requires lower
  loss than additive and null plus a strict majority of positive target
  margins. `joint` additionally requires success on the reused layouts.
  `both_tables` and `roles` are separate NLL diagnostics against the aligned
  and all-pairs heads together, and the role-averaged head respectively.
* `displacement` counts changes from fresh to distractor inputs. For
  unchanged retrieval and equal additions, `different` counts changes
  to the signed histogram vector. `norm_lower`, `norm_same` and
  `norm_higher` compare its squared norm. A vector can change while the
  norm stays fixed. A lower norm increases the centered feature.
* `fitting` includes all nine independent fits and parameter counts. For
  each scalar head, work counts visible IDs, distinct histogram bins
  and rows with a nonzero scalar. The null computes all counts but
  presents zero to its slope. For earlier heads, visits count unigram
  or pair contributions and coordinates count distinct feature keys.
  These different work units exclude audits and cannot establish a
  hardware speed ratio.

The scalar heads never receive row identity, role labels, template offsets
or gold page addresses. Their features use the two selected page contents.
The centered and pooled kernels are deliberately designed for similarity.
Repeated layouts under slot changes or renaming test invariance by
construction. New backgrounds share the old template, and a single seed
does not measure training variation. This experiment cannot establish
unseen task transfer, natural-language quality or a neural mechanism.
