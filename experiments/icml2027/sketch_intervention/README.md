# Inspecting the second address

[Design and interpretation](DESIGN.md) · [Reader](../sketch_trial/README.md) · [Paired inference](../sketch_decomposition/README.md)

Run the unmodified primary comparison first. For each authenticated development input, `run` reconstructs the four primary paths, verifies the supplied primary losses and accuracy bit for bit, then returns twelve loss and hit vectors, seven membership masks and diagnostic counts. Input scores are from a single frozen 16K F2 pass. The crop changes only the external index. All forecasts are computed before the evaluation step consumes the target. The underlying neural and sparse traces must already be causal.

~~~python
from sketch_trial.evaluate import evaluate
from sketch_intervention import run, counts
from sketch_decomposition import summarize, render
import numpy as np

rows = []
for args in authenticated_development:
    primary, _ = evaluate(*args)
    rows.append(run(*args, primary))

def panel(i):
    return {k: np.stack([r[i][k] for r in rows]) for k in rows[0][i]}

report = summarize(panel(0), panel(1), panel(2))
table = render(report)
usage = counts([r[3] for r in rows])
~~~

The diagnostics distinguish the original code change, changes in the effective 12-bit keys, changes in retrieved positions and changes in the final candidate IDs. The counters report how many revised and rotated requests coincide on all four tables despite an effective change. This distinguishes a weak placebo from a genuine difference in its performance.

Keep all row arrays private. The observations measure an intervention on a fixed trained reader. They cannot show that a new training run would learn the same policy, or that a larger context window would improve it.

## Generated checks

Run from the experiment directory with NumPy, SciPy and a C++17 compiler.

~~~bash
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s sketch_intervention/tests -v
~~~

These checks enumerate every single-bit rotation, cover the wraparound table, compare reordered scores with a dense vocabulary, exercise a repeat whose most recent occurrence changes as the prefix grows and verify the generated panel against the paired reducer. Repetition of a generated row cannot pass a directional check.
