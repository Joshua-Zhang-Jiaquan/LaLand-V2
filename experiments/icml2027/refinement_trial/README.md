# Counting the neural reads

[Registered results](TABLES.md) · [Checkpoint comparison and repeat distances](../query_profile/README.md) · [Registered comparison](DESIGN.md) · [Width controls](../width_trial/README.md) · [Single read on the larger sample](../single_backoff/TABLES.md)

The intervention changes the number of query projections inside a frozen F2. Both arms keep the trained pointer. Count the entire prompt and scored suffix, including the extra preparation used to test prefix invariance. Feed the returned view to the same causal trace function each time. The trace function must call the five-argument `prepare` on the view for every segment.

```python
import torch
from refinement_trial.switch import capture, validate

with torch.no_grad():
    with capture(frozen_f2, "single", 16384, check=True) as view:
        trace = causal_trace(view, document, check=True)
receipt = view.receipt()
validate(receipt, "single", 16384, check=True)
```

Use `eval()`, `requires_grad_(False)` and CPU weights. PyTorch must retain tensor version counters. Pass `intact` for the original model, `single` for the first query and `disabled` to verify the independent feedback switch. The hook counts actual projections and checks every segment before removing itself. With the extra suffix the 4K counts are 12 and 6. At 16K they are 36 and 18. Counts alone cannot establish a latency saving. Compare the intact trace with the frozen reference and the two single-query implementations with each other before bulk capture. Recompute both the archive and the endpoint scores under each intervention.

## Reduction

Pass two mappings to `refinement_trial.summarize(losses, hits)`. Their outer keys are `(mode, width)` for modes `intact`, `single` and widths 4, 16. The inner fields are `native`, `calibrated`, `contextual`, `context_alternative` and, only at 16K, `lookup4`. Use a nonnegative FP64 loss matrix and a Boolean hit matrix for each field, both 64 by 256. The caller checks identities, order, the frozen weights and the projection receipts. The reducer checks layout and applies one family of intervals to all twelve contrasts. Use `refinement_trial.render(summary)` for the Markdown table.

Use the same source order, suffix, training exclusions and private input protections as the [width study](../width_trial/DESIGN.md). Run the generated tests from the experiment directory with that directory, the project root and the block model on the Python path.

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -B -m pytest -q -p no:cacheprovider refinement_trial/tests
```
