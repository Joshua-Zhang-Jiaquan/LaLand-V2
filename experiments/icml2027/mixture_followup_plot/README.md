# Fixed-weight reader comparison

The renderer compares the same 75% contextual and 25% final Credit probability blend on two groups of familiar development histories. It uses only the Python standard library. The standalone HTML contains the same SVG, a narrow-screen layout and an expandable table of underlying losses and counts. It needs no network access, browser script or external asset.

## Inputs and use

From `experiments/icml2027`, supply the already validated fixed-weight JSON objects in group order. Use `mix-fixed-primary.json` for the first 64 and `mix-fixed-rest.json` for the other 172. Both use frozen F2 step 11,778 on 16K texts with 256 scored targets each.

~~~python
from mixture_followup_plot import html, svg

figure_text = svg(primary, rest)
standalone_page = html(primary, rest)
~~~

Both functions return UTF-8-compatible text and write no files. The caller authenticates the releases, their population, weights and common scoring procedure. The renderer checks the group sizes, three differences against the score levels, count totals and interval ordering.

## Reading the figure

Each gain subtracts the final Credit blend's loss from its comparator's loss in nats per target. The first comparison adds the blend to contextual scoring. The second replaces the final Plain head at the same 25% weight. The third compares Credit's first and final external reads at that weight. A win means lower mean loss on a history.

Whiskers use each group's reported paired pointwise 95% interval. The only combined statistic is the mean gain, computed as `(64 * first + 172 * other) / 236` because every history has the same number of targets. The chart keeps the two groups' intervals separate and computes no pooled test. Repeated development results cannot establish held-out generalization, an isolated mechanism or serving efficiency.

## Verification

~~~sh
python -BS -m unittest discover -s mixture_followup_plot/tests -v
~~~

The tests pin the released first-group aggregate and construct a synthetic second group entirely in memory. They verify plotted values and weights, signed interval geometry, accessible markup, offline operation, deterministic output after sorted JSON round trips and rejection of malformed inputs. They neither read the second group's results nor render artifacts to disk.
