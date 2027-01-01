# What do the four edited prompts tell us?

[Known-set matching](TABLES.md) · [How matching is scored](DESIGN.md) · [Additive diagnostic](ADDITIVE.md) · [Full reconstruction scores](ADDITIVE_RESULTS.md)

Both readers usually assign the right leading digit to each prompt **when an offline scorer knows all four digits and enforces one use each**. How much of that ordering can be reconstructed by adding the effects of the two edits independently in log space?

| Treatment of the four scores per digit | F1 digit NLL | F2 digit NLL | F1 matching | F2 matching |
|---|---:|---:|---:|---:|
| Recorded predictions | 0.60866 | 0.98181 | 100% | 97.5% |
| Additive fit to all four | 0.80734 | 1.08961 | 90% | 92.5% |
| Fit each missing combination from its three neighbors | 5.23237 | 3.96247 | 0% | 0% |

Loss is in nats, after conditioning on the answer being a digit. Removing the interaction in the four-cell fit raised digit loss by 0.19868 [0.14975, 0.24683] for F1 and 0.10780 [0.04440, 0.17035] for F2. F2's top-digit credit increased 3.75 points with a wide interval [−3.75, 11.25]. Top choices and probabilistic accuracy can move in different directions.

A large share of matching survives the four-cell fit. The reconstruction from three cells performs far worse. The [algebra](ADDITIVE.md) explains the relation. Excluding a cell multiplies the displacement from the live log scores by four. This is extrapolation using other predictions in the same family. **Neither variant estimates performance on new tasks.** A perfectly calibrated calculation can also have additive scores. Carries were fixed within families, so this analysis does not test sensitivity to a change in the carry. For training, ordinary full-answer token loss and single-prompt counterfactual accuracy are still essential. Matching is already close to ceiling on this panel.

The 95% ranges are paired, pointwise and descriptive for the 40 previously inspected backgrounds. See the [arithmetic replay](../sums_262/README.md) for the source records and setup. Run the public check from `experiments/icml2027` with the standard library.

```bash
set -eo pipefail
python -BS -m unittest discover -s answer_assignment/tests
python -BS -m answer_assignment.additive_report --sha256 11b3a3f3a2d301fe3ca17d6552b19e50f0379aca6d3e4c277537a46f0a07a70e | cmp - answer_assignment/ADDITIVE_RESULTS.md
```

Two private regradings produced identical summaries. With the same `run_reader` shell function and private roots as the arithmetic replay, use the following command to check the raw records again.

```bash
run_reader answer_assignment.additive_replay --pilot "$PILOT" \
  --f1 "$F1_FOLDER" --f2 "$F2_FOLDER" | cmp - answer_assignment/additive_results.json
```
