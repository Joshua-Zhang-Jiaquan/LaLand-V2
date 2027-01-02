# Development trajectories

The standard-library renderer consumes the aggregate CSV text produced
by [matched_screen](../matched_screen/README.md). It outputs a static SVG
for GitHub and an optional self-contained HTML page. Neither artifact
requires a network connection, external asset or script.

```python
from pathlib import Path
from screen_figure import svg, html

text = Path("trajectory.csv").read_text(encoding="utf-8")
Path("trajectory.svg").write_text(svg(text), encoding="utf-8")
Path("trajectory.html").write_text(html(text), encoding="utf-8")
```

## Reading the figure

The first row plots native loss minus final loss. Zero marks the native
baseline. The second row plots first-read loss minus final loss. Zero
marks the first-read baseline. Positive values mean lower loss after
refinement. Both rows use nats per target.

Every arm has its own plotting area. Vertical scales are shared within
each row. Values above the curves and the final dots mark the latest
shared checkpoint. All observations are plotted, without smoothing or
subsampling. The horizontal spacing is by checkpoint order because
the first few observations are more frequent. Use the printed training
steps to identify updates. Slope reflects change per sampled checkpoint.

The HTML page also shows top-one changes in percentage points and the
three absolute levels for loss and accuracy. Level plots share one
vertical scale across all three reads and arms. Use Tab and arrow keys
to change the measure. Use Enter or Space on an arm name to expand its
values at every step. The CSV retains full precision.

These are aggregate trajectories over reused development documents.
The figure has no uncertainty bands. Use the separate paired summary
for uncertainty at the latest shared step.

## Input checks

The primary arms are plain, confidence, follow and credit. The formatter
also accommodates up to two additional arms with the same schema.
All arms must supply the complete shared checkpoint sequence.
The renderer checks that the two loss and accuracy changes agree with
the aggregate levels. It reads no model weights or individual outcomes.

From `experiments/icml2027` run

```bash
python -B -m unittest discover -s screen_figure/tests -v
```

Generated fixtures cover 256, 1,024, 35,072 and 38,400 updates, including
flat and crossing trajectories, reversed row order, XML geometry,
keyboard-accessible controls and rejection of inconsistent inputs.
