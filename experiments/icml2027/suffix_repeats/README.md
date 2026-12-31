# Repeated passages account for much of the cache gain

[Diagnostic design](DESIGN.md) · [Measured contributions](paired-8834.json) · [Main transfer](../suffix_transfer/README.md)

This post hoc analysis starts from the [four-domain result](../suffix_transfer/paired-8834.json) at update 8,834. Under F2 with 16K neural context, exact reuse plus sequential weighting reduced teacher-forced loss by 0.402834 nats per target. **About 86% of that improvement came from 20.6% of the labels** belonging to spans of eight or more IDs that appeared verbatim before the scored suffix.

We mark a target if it lies inside a contiguous run of at least the specified length, with one complete copy in the 16,128-ID prompt and the other in the final 256 labels. Overlapping matches count once per target. Marking uses realized labels after the predictions are complete. The forecast has no access to those marks.

| Minimum run in IDs | Documents containing a match | Matched targets of 60,416 | Contribution on matched positions | Contribution elsewhere |
|---|---:|---:|---:|---:|
| 8 | 169 | 12,461 | +0.346805 | +0.056029 |
| 16 | 73 | 5,991 | +0.218573 | +0.184261 |
| 32 | 34 | 3,139 | +0.126945 | +0.275889 |
| 64 | 10 | 1,442 | +0.065477 | +0.337357 |
| 256 | 2 | 512 | +0.021547 | +0.381287 |

Both contributions use the entire panel as denominator. Each row partitions the same improvement. At the prespecified 16-ID threshold the paired intervals are [0.146394, 0.302231] on marked positions and [0.154623, 0.215475] elsewhere. The latter group can still include shorter repeats, runs across the boundary, or copying within the 256 targets. This is evidence of within-input reuse. It leaves pretraining contamination and non-copy reasoning unresolved.

## Is the result driven by writing the scored tokens back into memory?

Freezing the posting store at the boundary while allowing the query to use earlier visible labels retained **+0.365894** nats [0.286476, 0.454466] of gain on F2. Appending each revealed token helped by another +0.036940 [0.023612, 0.051879]. Posting candidates differed at 5,447 of the 60,416 positions. Only earlier tokens could enter either predictor.

The ten largest document gains contributed 30.66% of the net effect. Removing those ten post hoc and rebalancing domains left +0.291214 nats. The main results include every example. A single-document deletion left the gain between +0.382059 and +0.405458 nats. All intervals use 10,000 paired document draws within domain at seed 42. These describe the same reused development panel.

The first reconciliation failed when JSON sorted domain keys differently from an in-memory record. Keyed comparison restored agreement. The regression test also requires a genuine numerical change to fail.

```bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python -B -m unittest discover -s suffix_repeats/tests
python -B -m historical_reader suffix_repeats.run --root "$ROUND" --pilot "$PILOT" \
    --archive "$ARCHIVE" | cmp - suffix_repeats/paired-8834.json
```
