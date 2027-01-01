# One read or two at matched exposure?

[Compare the four readers](stages.svg) · [Full precision table](stages.csv) · [Training design](../cycle_four/README.md) · [Effect of the second correction within one trained reader](../read_paths/README.md)

![Ordinary loss, revised answers, full-context penalty and cost-adjusted gains](stages.svg)

The flat two-query model F2 has the lowest 16K ordinary loss at all three completed endpoints. Its margin over F1 shrinks from **0.359%** at 131K to **0.341%** at 262K at equal retained optimizer cost. Both paired intervals contain the 0.5% target. This comparison uses different trained models. It cannot isolate the effect of changing the query at inference.

At 262K the high/low two-query reader H2 gives the latest answer on **35 of 40** revisions. F2 does so on **28 of 40**. H2 has worse ordinary loss. Swapping to the full window from the last 4K also raises mean packed-text loss for each of the four readers. The 10B decision remains open.

## Reading the results

- All four readers have 200,693,283 parameters and share seed 42. One means one read. Two changes the query while keeping the selected pages and the memory fixed. H separates the high and low modules.
- Ordinary NLL scores 256 development documents with up to 16K positions. The full and 4K losses use the same final targets on a different panel of 40 packed histories. Positive full minus 4K values penalize the longer view. Rates on injected facts, removed answers, replacements and stale answers each have a denominator of 40.
- The [matched optimizer comparison](../terminal_cost/README.md) uses the lower cumulative optimizer clock of the two readers within each family. It interpolates the other reader between measured checkpoints only. Positive gains favor two reads. Blank cells indicate an unavailable comparison. A point on that clock excludes development scoring, checkpoint writing, queueing and serving.
- The [shared comparison](../shared_stages/README.md) measures bits per UTF-8 target byte on sixteen texts at 4K. Training budgets and model sizes differ. Each domain receives a quarter of the weight.
- Intervals are the paired development intervals in the linked records. The same examples recur across checkpoints. The figures support within-stage comparisons. A change between stages can reflect training exposure as well as context length. No confirmation or test results enter these files.

## Reproduce offline

Run from the ICML experiment directory on CPU with the repository sources on the Python module path.

```sh
python -BS -m unittest discover -s stage_results/tests -q
python -BS -m stage_results.render csv | cmp - stage_results/stages.csv
python -BS -m stage_results.chart | cmp - stage_results/stages.svg
python -BS -m stage_results.render html > matched-stages.html
```

The offline page uses radio buttons and CSS to switch between stages. Keyboard navigation works with Tab and the arrow keys. It requires no server, network or JavaScript. The [loader](load.py) pins every input file and cross-checks stage identities, gate history, paired populations, losses and optimizer brackets. A missing reader, unreviewed checkpoint or partially assembled endpoint prevents publication.
