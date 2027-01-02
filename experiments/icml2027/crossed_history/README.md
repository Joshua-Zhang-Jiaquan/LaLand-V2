# Keep neural and lexical history separate

[Study design](DESIGN.md) · [Missing semantic features](MISSING.md) · [Aligned measurements](../history_profile/README.md) · [Short input adapter](../crossed_capture/README.md) · [Semantic ablation](../semantic_crop/README.md)

The known F2 result at 4K neural input and 16K lookup, 3.034984 nats, concerns calibrated copy. This study tests whether a contextual reader also benefits from access to older words with a short neural history. It distinguishes three cases.

- **RL** keeps earlier IDs for lexical lookup. Only the last 4K neural keys participate in similarity and exposure calculations.
- **RA** also receives the 12,288 earlier neural keys, followed by exactly the same 4K keys as RL. Building these earlier keys requires neural computation.
- **RP** uses the same number of archived keys with their historical alignment disrupted. Each key still comes from the older, already observed segment.

The three controls with separate confidence coefficients use the same interventions. Compare each with the earlier aligned reader and record the lexical and shared-gate results at the same short neural width.

## Replay contract

1. Authenticate the [same 64 texts](../context_trial/DESIGN.md), frozen F2 checkpoint and original transfer model choices. Recreate the matched 4K and 16K scores. No renormalization or prompt-dependent fitting is allowed.
2. Use [crossed_capture](../crossed_capture/README.md) inside the [intact query counter](../refinement_trial/README.md). Verify the exact 4K output, older vocabulary coverage, short pointer and both prefix masks. Keep the longer lexical support independent of the neural crop. The previously unavailable C4_16 greedy measurement requires this recapture.
3. Apply the original lexical and shared forecasts to the new long trace. Use [semantic_crop](../semantic_crop/README.md) to restrict its neural keys while retaining global word slots. Run the aligned-width identity and [mutation checks](DESIGN.md). Treat failed checks as exclusion of the affected comparison.
4. Pass the losses and greedy hits for all 21 paths to the reducer. Rows are the 64 documents, rotating English, Chinese, math and QA. Columns are the last 256 targets. Keep membership out of all forecasts.

```python
from crossed_history import PATHS, PAIRS, render, summarize
from history_profile import bucket
import numpy as np

membership = np.stack([bucket(x) for x in complete_unsigned_documents])
assert set(loss) == set(hit) == set(PATHS)
report = summarize(loss, hit, membership)
markdown = render(report)
```

The input losses are FP64 and hits Boolean. The reducer checks shapes, counts, decision rules and width-specific contributions. It cannot authenticate inputs or prove a record causal. Keep individual traces and identities private.

## Work and missing probability mass

Use [the cost reducer](cost.py) on the 64 ordered private records after authenticating the first complete scoring pass. Keep timing pairs in wall and process CPU seconds. Include the starting residual support for the local keys under all three missing-feature values, archived keys and the permuted control. Verify that changing the value leaves starting support and masses fixed.

```python
from crossed_history import cost

rows = [{k: r[k] for k in ("index", "times", "work", "gates")} for r in records]
work = cost.summarize(rows)
print(cost.render(work))
```

These offline stages share computations and include diagnostic work. Use the results to quantify work, buffer dimensions and exposure to the missing feature. A deployment speed comparison requires separate matched requests.

## Generated tests

From `experiments/icml2027` with Python and NumPy, run

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
for group in crossed_capture local_addresses semantic_crop crossed_history; do
  python -B -m unittest discover -s "$group/tests" -v
done
```

An independent generated frequency bootstrap checks the simultaneous bands. A private replay also reproduced 13 reference scores on the first text at each aligned width. The aligned check does not estimate quality for any new path.
