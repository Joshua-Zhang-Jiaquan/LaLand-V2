# Keep neural and lexical history separate

[Study design](DESIGN.md) · [Missing semantic features](MISSING.md) · [Aligned measurements](../history_profile/README.md) · [Short input adapter](../crossed_capture/README.md) · [Semantic ablation](../semantic_crop/README.md)

The known F2 result at 4K neural input and 16K lookup, 3.034984 nats, concerns calibrated copy. This study tests whether a contextual reader also benefits from access to older words with a short neural history. It distinguishes three cases.

- **RL** keeps earlier IDs for lexical lookup. Only the last 4K neural keys participate in similarity and exposure calculations.
- **RA** also receives the 12,288 earlier neural keys, followed by exactly the same 4K keys as RL. Building these earlier keys requires neural computation.
- **RP** uses the same number of archived keys with their historical alignment disrupted. Each key still comes from the older, already observed segment.

The three controls with separate confidence coefficients use the same interventions. Compare each with the earlier aligned reader and record the lexical and shared-gate results at the same short neural width.

## Evidence from the same 64 development histories

[All 21 paths](PRIMARY.md) · [Missing-key sensitivity](SENSITIVITY.md) · [Work and memory](WORK.md) · [Aggregate](result.json)

**Keep an aligned archive as a quality reference.** With 4K of neural input,
adding the aligned earlier keys reduced loss by 0.140615 nats per target,
with a simultaneous 95% interval of [0.107104, 0.174126]. It improved 63 of
64 histories, and all four domain means. Keeping the same keys and shifting
their alignment by 6,144 positions gave up 0.127495 [0.102056, 0.152933].
The corresponding two contrasts also favored aligned keys with the
separately fitted confidence alternative.

| Reader | Neural input | Earlier keys | Loss | Greedy hits |
|---|---|---|---:|---:|
| R4 | 4K | None, lexical lookup also short | 2.793136 | 7,962 |
| RL | 4K | None, lexical lookup extended to 16K | 2.778280 | 8,106 |
| RP | 4K | Rotated | 2.765160 | 8,070 |
| RA | 4K | Aligned | **2.637665** | **8,266** |
| R16 | 16K | Full sequence | 2.640240 | 8,252 |

The last four rows have the same 16K word history. All use frozen F2 at
step 11,778 and the same 16,384 next-token targets under accepted prefixes.
RA minus R16 was −0.002574 [−0.006279, +0.001131]. That contrast does not
resolve an advantage for either approach. With no earlier keys, RL exceeded
R16 by 0.138041 [0.104196, 0.171886] and missed the 0.05 tolerance. The gains
from R4 to RL and from the shared lexical gate SX to RL were also unresolved.
The five decisions held for all three missing-share conventions.

![Simultaneous intervals and the five registered decisions](comparison.svg)

### Two different effects on distant repeats

There were 946 targets whose last occurrence lay more than 4,096 positions
back. Restoring the archive to RL improved their loss by 2.110150 nats
**within this subset**, with 99 newly correct predictions and no losses.
They contributed 0.121839 of the 0.140615 overall improvement. RL itself
had lost 0.95392 nats on these targets versus R4. The local path gives no
semantic mass to older-only words. Part of the gain may be a recovery from
that support restriction.

For the aligned versus rotated comparison the same distant group contributed
only 0.016072 of 0.127495. Targets with an occurrence inside the crop
contributed 0.125535 and unseen targets contributed −0.014569. These slices
are descriptive. Neither contrast establishes exact distant reasoning.
The rotation changes several derived reader features together.

### Cost and interpretation

RA requires 12,288 earlier hidden vectors. These came from the earlier
causal portion of the full F2 pass. They cost **15 MiB** at BF16 in addition
to the 5 MiB local keys and require prior neural work. The two dense
similarity products require four times as many multiply-accumulates as
on the local path. This measurement provides a quality target for a compressed
or sparse archive. It establishes no end-to-end savings, performance on
fresh texts or success at 262K.

The two aggregate reductions were byte identical. Bootstrap frequencies
independently reproduced each paired family. See [the checks](verify.py)
and [sensitivity](SENSITIVITY.md) for the 91 prefix comparisons. To rebuild
and verify the public reports from the experiment directory, run

~~~sh
python -B -m crossed_history.release
python -B -m crossed_history.release --html crossed-64.html
~~~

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
