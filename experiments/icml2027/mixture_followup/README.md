# The frozen blend on 172 more development histories

[Loss comparisons](TABLES.md) · [Greedy predictions](GREEDY.md) · [First 64](../mixture_transfer/README.md) · [Source checks](__init__.py) · [Fixed-weight comparison](../mixture_transfer/MIXTURE_CHECK.md)

**The two readers helped together on both groups.** On the next 172 histories
the mixture reduced loss from 2.832652 to **2.819505 nats per target**. It won
on 147 of 172 histories. Dropping the largest gain left 0.012873 nats. This
is the second part of a reused development set, with reader selection done
earlier on 48 separate training-validation histories.

Across 44,032 next tokens, the blend also got [205 more choices right](GREEDY.md)
than contextual alone. Its one-hit lead over Follow was inconclusive.

![Paired gains using the same reader mixture in both groups](comparison.svg)

## What to keep

Keep F2 at step 11,778. On its shared outputs, mix next-token probabilities
from the contextual reader (75%) and the transferred Credit head after its
second read (25%). That head has 46,338 parameters and comes from Relay9
step 4,096. The observed advantage covers the mixture as a whole. A cost
comparison still needs to include all retrieval and scoring operations.

| History group | Contextual | Mixture | Mean gain | Pointwise 95% interval | Wins |
|---|---:|---:|---:|---:|---:|
| First 64 | 2.640240 | 2.622000 | 0.018240 | [0.012272, 0.025311] | 55/64 |
| Remaining 172 | 2.832652 | 2.819505 | 0.013147 | [0.011229, 0.015195] | 147/172 |
| All 236, descriptive | 2.780472 | 2.765944 | 0.014528 | — | 202/236 |

The two gains each have adjusted p = 0.000780 in the original 39-comparison
family. The additional group comprises 43 histories each for English, Chinese,
math and QA. Its domain gains were 0.010527, 0.016456, 0.008882 and 0.016723.
All three rows score 256 accepted continuations per document at 16K.
The combined row contains 60,416 targets. No confidence interval or p-value
is constructed for the combined row from the two reported intervals.

## Which improvement matters?

The **Plain** version with the same 25% weight retained 88.49% of the
improvement on the first 64 and **86.13%** on the next 172. Use it as a
direct control. In the second group the extra gain from Credit over Plain
was 0.001823 [0.001115, 0.002544]. It was 0.000798 over Follow and 0.004809
over Credit's first read. All three comparisons had adjusted p = 0.000360
in the 18-comparison follow-up. Each estimate was below the registered
0.01-nat practical margin. The same nine alternatives to the selected
mixture remained unresolved. Keep the training-selected weight.

With all 236 histories, relative loss improved 0.523% over contextual.
The second group alone improved 0.464%. Neither figure resolves the
project-wide matched-cost criterion. These measurements reuse one seed
and one trained decoder, with no independent confirmation, cost match or
longer input. The first group's [greedy result](../mixture_transfer/GREEDY.md)
covers 16,384 targets. This report concerns likelihood. It makes no new
claim about generation, greedy accuracy, or which state update is necessary.

## Reproduction and scope

METHOD released the [39-comparison aggregate](mix-rest.json) and the
[18-comparison aggregate](mix-fixed-rest.json). Their original bytes
are pinned here. The [seven earlier means](reference.json) are a minimal
projection of the 236-document F2 reference. The earlier 64 and later
172 reconcile exactly within 10⁻¹¹ nats to those earlier means.

We checked the frozen selection, head and model identity, comparison lists,
weights, convexity, equal-domain means, paired counts, omission bounds,
raw probability grid, Holm adjustment, factor of two for the planned groups
and practical decisions. Eight shared contrasts agree in all unadjusted
fields across both families. The checks and chart generation use only the
released aggregates. They do not reconstruct individual scores or rerun
the bootstrap. Run from `experiments/icml2027`.

~~~sh
python -B -m unittest discover -s mixture_followup/tests -v
python -B -m mixture_followup.tables | cmp - mixture_followup/TABLES.md
python -B -m unittest discover -s mixture_followup_plot/tests -v
python -B - <<'PY'
from pathlib import Path
from mixture_followup import validate, records
from mixture_followup_plot import svg, html
primary, rest = validate(*records())
target = Path("mixture_followup/comparison.svg")
assert target.read_text() == svg(primary, rest)
Path("mixture-236.html").write_text(html(primary, rest))
PY
~~~
