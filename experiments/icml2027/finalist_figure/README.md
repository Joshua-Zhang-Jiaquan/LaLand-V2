# Four nominees at equal training exposure

[Static SVG](nominees.svg) · [Full precision CSV](nominees.csv)

![Causal loss, linked exact answers, net key recovery and measured training rate](nominees.svg)

The [38-screen inventory](../../../results/icml2027/qualification/shortlist-38.json)
contains 32 component runs and six objective runs. The figure shows the two
development picks in each component group. S37 and S30 led their groups on text
loss. S27 and S28 represent net key recovery. These measurements cover one seed
and the first 512 updates only. Training cost varies by model. The figure makes
no claim about continuation results, authorization or a causal effect of changing
the reader.

## Reading the measurements

- Each update covers 524,288 training positions. Markers use the four shared
  evaluation steps. Connecting lines aid comparison. Each arm also has a
  time-triggered evaluation outside that grid.
- Text loss averages causal NLL equally across English, Chinese, math and QA.
  The CSV includes the same target text with a 4K prefix at step 512. The
  reported 16K ranking alone cannot establish a benefit from longer context.
- Linked exact counts correct answers with the learned reader across four
  tasks of 128 queries each. Net single-key recovery subtracts correct answers
  after evidence removal from correct answers with evidence. The two tasks
  have different denominators. The first two bars use full scales of 512 and 40.
- Rate is the aggregate measured training throughput from updates 21–120
  across eight H100s. The SVG rounds positions per second to the nearest
  integer and uses a zero to 500,000 scale. This rate excludes evaluation and
  checkpoint overhead.

## Reproduction

Run from `experiments/icml2027` with a standard Python installation.

```sh
python -B -S -m finalist_figure
python -B -S -m unittest discover -s finalist_figure/tests
python -B -S -m finalist_figure --render
```

The first command verifies both files byte for byte. Only the last command
replaces them. [Source checks](records.py) pin the inventory and the four
public reports in [screens](../../../results/icml2027/screens/), validate
model identities and matched exposure, and reconcile the endpoint metrics.
The CSV records report and checkpoint digests from this public evidence.
Reproduction requires neither model weights nor individual case records.
