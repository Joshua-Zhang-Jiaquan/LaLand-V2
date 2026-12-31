# Where does the two-query reader gain?

31 December 2026 · [Protocol](DESIGN.md) · [Development results](development-8834.json) · [Training-stream intervention](mechanism-8954.json)

The two trained readers differ on targets where a four-token index cannot propose a continuation. The estimate is positive in both panels. **Only the training-stream panel has a positive lower limit.** On that panel, toggling the second read in the trained F2 model has a much smaller effect with an interval spanning zero. The trained-model difference alone gives little guidance about whether the extra read earns its cost.

## Development, step 8,834

Both readers use the same 16K view and the original cue-enabled predictions on 236 development documents. We inspect the last 256 targets per document. A visible-prefix scan verifies every index decision. This analysis reuses the [previous panel](../suffix_transfer/README.md) and the registered lexical rule. No external cache is added to either score.

| Prior four-token key | Targets | Share | F1 minus F2 within group | Contribution to full mean with 95% interval |
|---|---:|---:|---:|---:|
| No entry, primary | 42,197 | 69.84% | +0.00650 | +0.00454 [−0.00239, +0.01130] |
| At least one entry | 18,219 | 30.16% | +0.00913 | +0.00275 [−0.00204, +0.00737] |
| All | 60,416 | 100% | +0.00730 | +0.00730 [−0.00160, +0.01600] |

All scores are nats per target. Positive differences favor F2. Contributions include zero for targets outside the group, so the first two rows sum to the overall mean before rounding. The intervals use 10,000 whole-document resamples within domain, seed 42. The primary interval crosses zero. The small positive estimate on completely unseen IDs is also inconclusive. Those labels use each actual target and serve attribution only.

## Continuous training histories, step 8,954

The [within-F2 replay](../read_paths/RESULTS.md) uses native 16K and 65K views. The long native view is called `long` in the source archive. The separate cue intervention would change the model, so it is excluded. We hold the 65K eligibility labels fixed for both lengths. For 17,715 of 28,160 targets the visible four-token key has no known successor. Contributions below include zeros for all remaining targets.

| Contribution on no-entry targets | 16K | 65K | Paired change |
|---|---:|---:|---:|
| Trained F1 minus trained F2 | +0.01153 [+0.00484, +0.01817] | +0.01118 [+0.00429, +0.01798] | −0.00036 [−0.00227, +0.00163] |
| Enable all F2 second-query paths | +0.000002 [−0.000191, +0.000197] | +0.000061 [−0.000124, +0.000246] | +0.000059 [−0.000201, +0.000319] |
| Same change with copying disabled | −0.000006 [−0.000214, +0.000184] | +0.000030 [−0.000163, +0.000216] | +0.000036 [−0.000224, +0.000294] |

Each resample keeps both members of a reciprocal pair. The 55 pairs retain their original domain proportions. The 65K trained-reader difference is +0.01522 over all targets. Its full-panel change from 16K is +0.00041 [−0.00199, +0.00295]. The evidence for a reader difference here says little about extra context or the direct effect of the second query. A missing four-token entry still permits short matches, neural copying and other forms of retrieval.

The two panels have different populations, checkpoints and interventions. Their estimates cannot be pooled. The continuous histories belong to the training stream and were scored before their first scheduled use. No confirmation or test data enter these diagnostics. The original 112,640-term numerical comparison is reproduced exactly, including five FP32 discrepancies above 0.0002 and a maximum of 0.000220. The second-query changes use matched FP64 arithmetic on both sides.

## Reproduction

Run from the ICML experiment directory in the archived CPU environment. Set the three roots to the campaign, pilot and private derived material. The private directory contains the previous pointer archives, `source-65-$STEP/`, `source-65-$STEP.json`, `read-paths-$STEP/` and `read-paths-$STEP.json`. Use the separately reviewed hashes for the source report, window report and intervention report. On a checkout with newer training readers, prefix each analysis module with `historical_reader` as below.

```sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m historical_reader match_scope.development \
  --root "$CYCLE_FOUR" --pilot "$PILOT" --archive "$ARCHIVE"
python -B -m historical_reader match_scope.mechanism \
  --root "$CYCLE_FOUR" --pilot "$PILOT" --archive "$ARCHIVE" \
  --step "$STEP" --expected "$SOURCE_SHA256" \
  --profile-pin "$WINDOWS_SHA256" --paths-pin "$PATHS_SHA256"
```

Both checkpoints passed the required review. The case-level archives remain private.

## Repeated measurement at step 10,882

The [same 110 histories](mechanism-10882.json) have 17,715 of 28,160 target slots where the four-ID lexical key has no known successor. The table gives contributions to the overall mean, keeping the other group at zero. Nats per target, with 95% paired intervals. Positive values favor F2 or enabling the second query.

| 65K neural input | No entry | At least one entry | All targets |
|---|---:|---:|---:|
| Trained F2 versus trained F1 | +0.01229 [+0.00549, +0.01895] | +0.00299 [−0.00229, +0.00828] | +0.01528 [+0.00664, +0.02428] |
| Second query within frozen F2 | −0.000074 [−0.000296, +0.000141] | +0.000022 [−0.000113, +0.000160] | −0.000052 [−0.000317, +0.000207] |

The no-entry contribution is about 80% of the cross-model point estimate. A missing entry says only that the tested lexical rule abstained. Other matches and the internal pointer remain possible. The frozen-query contrast is much smaller and uncertain. This training-stream comparison cannot resolve which part of training produced the gap.
