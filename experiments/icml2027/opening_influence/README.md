# Pair sensitivity of the 524K opening comparison

This post hoc diagnostic asks whether a few reciprocal pairs could move the
[original F2 effects](../remote_endpoint/TABLES.md) across zero. It uses all
20 pairs from the [development study](../remote_endpoint/DESIGN.md) at
step 11,778. The input comes from CPU BF16 scoring of one training seed.
No scoring, model access or resampling takes place here.

For each pair, sum the signed differences in the stored FP32 losses across
both recipients and their final 256 targets each, then divide by 512. Count
strictly positive and exactly tied effects before rounding. Count a joint
positive only when the **same pair** has positive native length and exchange
effects. The median averages the two central pair effects.

Delete each whole pair in turn. Average the remaining pair effects separately
in English and Chinese, then give each language half the weight. This keeps
the language mix fixed even when only nine pairs remain in one language.
The extrema summarize all 20 deletions. A shift across zero indicates
sensitivity to a single pair. The original bootstrap can omit several pairs
or repeat the same one, so a stable deletion sign can coexist with a wide
bootstrap interval. The deletion range carries no confidence level.

## Contrasts and interpretation

- Length gain is crop loss minus intact full loss. Exchange is exchanged
  full loss minus intact full loss. Their difference is exchanged full loss
  minus crop loss, calculated directly from the two channels. Subtracting
  published interval endpoints would ignore pairing.
- Repeat the two gains with the direct copy pointer disabled. For each native
  gain, the second-query interaction subtracts its one-query value from its
  two-query value, holding training weights fixed.
- For the linear contrast, disable direct copying, fix ordered addresses,
  and subtract exchange with both linear paths disabled from exchange with
  those paths enabled. The disabled input flags and target losses must match.

The 524,288-position histories pack multiple records. A minimum of 265,984
intervening positions separates each exchanged token from the first target.
The result cannot establish comprehension within one document, generalization
to new seeds, or a training benefit from the second query. This diagnostic
leaves the original decision criteria and outcomes unchanged.

## Reproduction

Run from `experiments/icml2027` with standard-library Python 3.11 or newer.
The private path must point to the approved archive containing `bind.json`
and all 20 original pair files. Direct the aggregate to a separate file.
The private replay checks the exact archive receipt, binding, route
commitments, control and published means overall and in each language.
The receipt hashes the GNU SHA256 listing in binding then pair order.

```sh
python -BS -m unittest discover -s opening_influence/tests
python -BS -m opening_influence.analysis --private "$PRIVATE" \
  --sha256 fafb4781809b22d609156bfe9491625212d00adaf46b5e02966bb81e24290335 \
  > "$PUBLIC_JSON"
```

Independently reproduce and verify the aggregate digest before publication.
The public command needs only that aggregate, its reviewed SHA256 and the
published parent records. It checks the means, counts and range consistency.
Exact sign counts, medians and deletion ranges require private replay.

```sh
python -BS -m opening_influence.table --aggregate "$PUBLIC_JSON" --sha256 "$PUBLIC_SHA"
```

## Result at 10 billion positions

[Eight contrasts](TABLES.md) · [Published summary](summary.json)

Eight of the twenty pairs favored the intact history in both primary
comparisons. One of the twenty deletions made both means negative together.
The additional exchange effect of the second query was positive on 16
pairs. Its mean stayed positive after every single deletion. This
secondary contrast measures sensitivity to which opening was present.
It does not show an increase in the benefit of the longer input.
The joint deletion count was added after inspecting the individual ranges.

```sh
python -BS -m opening_influence.table --aggregate opening_influence/summary.json \
  --sha256 920e36260d9c51f3fe24cf96e6ff29dc76b78ee960f4670dc07bee2356f5a7d3 | cmp - opening_influence/TABLES.md
```

## Explore the four comparisons locally

Run `python -BS -m opening_influence.display > opening.html` and open
the output in a browser. Select the history intervention, the second
query or one of two neural bases for the [external continuation index](../remote_length/TABLES.md).
Expand any row for the English and Chinese results. The available
single-pair sensitivity ranges concern the neural comparisons.
The four panels have separate horizontal scales and use no external
scripts, network services or raw examples.
