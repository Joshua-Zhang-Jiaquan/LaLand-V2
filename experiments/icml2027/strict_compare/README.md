# Filtering distant exact matches

[Fixed comparison](DESIGN.md) · [Online implementation](../strict_history/__init__.py) · [Training diagnostic before 131K](evidence/step-10882.json) · [Unfiltered comparison](../dual_history/README.md)

At step 10,882 the stricter rule reduced the number of recipients made worse by distant access from **45 to 24 of 72**, relative to the buffered cache with the 65K neural reader. It also **lost 0.00325 nats per target on average** to the original two-length policy. Filtering discarded informative matches along with misleading ones. Retain the original policy as the reference. The paired result follows.

## After 131K training

At the [primary endpoint](evidence/step-11394.json) filtering still traded mean loss for fewer regressions. On 65K neural context, the recipient count made worse relative to the buffered predictor fell from **46 to 24 of 72**. Clipped mean harm over all recipients fell by 0.000571 [0.000386, 0.000764] nats per target. Filtered predictions had **higher average NLL by 0.002981** [0.000502, 0.005966] than the unfiltered dynamic mixture.

The filtered policy gained 0.004668 [0.000358, 0.010505] over the buffered predictor. Exchanging the earliest history cost 0.004679 [0.000329, 0.010547]. The comparison against static mixing was +0.000287 [−0.000225, +0.001035]. Neither the joint rule nor a separate claim for adaptive weighting passed. The 131K neural control also scored worse than the unfiltered mixture by 0.002995 [0.000502, 0.006002]. Two complete replays matched. The [bounded alternative](../guard_replay/README.md) reports a separate comparison at a fixed loss budget.

## Same neural probabilities and one index

Both policies use the same neural predictions, last four postings and shorter crop. Only the new child requires a match longer than the buffered winner and longer than the four-token key. Equal-length ties go to the shorter crop. At each position the gate first constructs the full predictive distribution. Only then can the emitted token update the two likelihood ratios. The scores here are teacher-forced.

The unfiltered index changed successor votes at 609 of 18,432 target positions. Filtering admitted the full candidate list 196 times and changed 168 votes. There were no admissions on 31 recipients. Each admitted list contained a winning successor at least 65,537 positions back. Exchanging the oldest region left 20 admissions, in seven recipients. These counts concern candidate lists and votes. The running weights can affect later predictions even without a new admission.

## Results at the first checkpoint

Every entry is in nats per target. Positive differences favor the filtered dynamic policy. The last row is the reduction in average loss increases after clipping each recipient's change at zero. All 72 recipients enter this calculation. A change in the number of improved recipients does not imply a change in the same direction for the mean.

| Reference or measure | 65K neural context | 131K neural context |
|---|---:|---:|
| Original dynamic | −0.00325 [−0.00648, −0.00058] | −0.00322 [−0.00643, −0.00057] |
| Buffered posterior | +0.00479 [+0.00037, +0.01070] | +0.00449 [+0.00038, +0.00993] |
| Filtered child alone | +0.00076 [+0.00017, +0.00138] | +0.00077 [+0.00018, +0.00140] |
| Equal blend of children | +0.00029 [−0.00023, +0.00105] | +0.00023 [−0.00021, +0.00084] |
| Exchanged dynamic | +0.00480 [+0.00033, +0.01074] | +0.00451 [+0.00035, +0.00997] |
| No external index | +0.39510 [+0.27463, +0.53685] | +0.39301 [+0.27343, +0.53418] |
| Reduction in mean positive increases | +0.00056 [+0.00037, +0.00076] | +0.00056 [+0.00037, +0.00076] |

Intervals are pointwise paired 95% estimates from 10,000 stratified draws. Only three pairs are English and 33 are math. These results describe one seed on a reused training diagnostic. They give no estimate of benchmark accuracy, full-scale throughput or out-of-sample improvement. The original two-length measurement remains unchanged.

## Replay

Use the [original analysis environment](../historical_reader/README.md) from the experiment directory. The source archive, cache result and two-length report must be complete and already authenticated. The strict comparison can only replay them.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python -B -c 'from historical_reader import launch; import sys; launch(["-m","strict_compare.run",*sys.argv[1:]])' \
  --root "$ROUND" --pilot "$PILOT" --archive "$ARCHIVE_10882" \
  --source "$SOURCE_SHA" --receipt "$CUMULATIVE_RECEIPT" \
  --cache aa89a9ac1e452ac072135a741cd8725804d246d2eadc48162390fd4c9073416f \
  --expected b5514910505b41f0f86214fed394144f8a8f78bb0bd9482d03feddce40a3f382 \
  | cmp - strict_compare/evidence/step-10882.json
```

For the paired endpoint, supply both chronological values to each of `--archive`, `--source` and `--receipt` and use the two independently reviewed late hashes. The primary decision is undefined before that endpoint.
