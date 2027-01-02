# Comparing four trained readers at step 25,344

[Previous check at 19,200](../relay9-19200/README.md) · [All intervals](TABLES.md) · [Aggregate](summary.json) · [102 checks](trajectory.csv) · [Reproduction](../../../../experiments/icml2027/screen_ingest/README.md)

Each run started with the same flat F2 step 11,778 weights and trained the backbone, pointer and reader together. These runs have now processed **9,965,666,304 additional training positions each**, including repetitions. Each development check uses the same 64 familiar 16K histories and the same 16,384 accepted next tokens.

**Follow had the lowest loss. Credit had the most correct predictions.** At the registered endpoint neither difference between these two readers was resolved. Confidence, Follow and Credit all surpassed Plain on both metrics. Follow also improved on Confidence in loss. Its advantage over Credit was just 0.000717 nats, while Credit answered 38 more next-token positions correctly.

The [frozen-reader comparison](../../../../experiments/icml2027/relay_pair/step-25344/README.md) changes the interpretation. Credit gained 228 hits over the full contextual reader but its observed loss was higher. None of the four trained readers demonstrated lower loss than that reference.

| Reader | Native | After one read | After two | Hits | Accuracy |
|---|---:|---:|---:|---:|---:|
| Plain | 3.480372 | 2.704012 | 2.680013 | 8,381 | 51.154% |
| Confidence | 3.481554 | 2.683381 | 2.663039 | 8,437 | 51.495% |
| Follow | 3.479634 | 2.681723 | 2.657467 | 8,442 | 51.526% |
| Credit | 3.481581 | 2.683677 | 2.658184 | 8,480 | 51.758% |

Loss is in nats per target. The table below compares the second outputs. Positive values favor the first named reader. The paired document intervals use the same resamples across the six alternatives within each metric.

| Comparison | Loss gain [joint 95%] | Accuracy gain in points [joint 95%] |
|---|---:|---:|
| Confidence over Plain | 0.016974 [0.011687, 0.022261] | 0.3418 [0.0244, 0.6592] |
| Follow over Plain | 0.022546 [0.016633, 0.028459] | 0.3723 [0.0379, 0.7067] |
| Credit over Plain | 0.021829 [0.014459, 0.029200] | 0.6042 [0.1913, 1.0172] |
| Follow over Confidence | 0.005572 [0.001442, 0.009703] | 0.0305 [−0.2148, 0.2758] |
| Credit over Confidence | 0.004855 [−0.000430, 0.010141] | 0.2625 [−0.0406, 0.5655] |
| Credit over Follow | −0.000717 [−0.004824, 0.003390] | 0.2319 [−0.0665, 0.5303] |

![The four reader trajectories through update 25,344](trajectory.svg)

## What changed over the last 6,144 updates?

| Reader | Second-read loss gain [joint 95%] | Extra hits | Loss gain since 19,200 | Mean of later checks | Times lowest |
|---|---:|---:|---:|---:|---:|
| Plain | 0.023998 [0.017469, 0.030528] | +39 | +0.000668 | 2.680382 | 0 |
| Confidence | 0.020342 [0.014195, 0.026488] | +54 | -0.000009 | 2.664395 | 0 |
| Follow | 0.024257 [0.016626, 0.031887] | +66 | +0.002090 | 2.660981 | 14 |
| Credit | 0.025493 [0.017934, 0.033052] | +97 | +0.003579 | 2.661026 | 10 |

These are the 24 checks after step 19,200. The last two columns average checkpoints equally and count the lowest loss at each one. These measurements are correlated. Repeated monitoring, reader selection and training-seed uncertainty lie outside the reported intervals.

Follow recorded the lowest loss on 14 of the last 24 checks and Credit on ten. Their mean losses differed by only 0.000045. Choosing the best earlier checkpoint for each reader would change the experiment. These two readers remain useful comparators for loss and top-one accuracy respectively.

**All four training jobs closed successfully.** Plain ended at 25,360 updates. Confidence, Follow and Credit ended at 25,376. Use only the last common scored step of 25,344 for endpoint results. Additional updates required to close the jobs are included in the cost below.

| Reader | H100s | Runtime in seconds | H100-hours |
|---|---:|---:|---:|
| Plain | 8 | 32,792 | 72.8711 |
| Confidence | 8 | 32,816 | 72.9244 |
| Follow | 8 | 32,833 | 72.9622 |
| Credit | 8 | 32,781 | 72.8467 |

The four scheduler receipts total **291.6044 H100-hours**. The 128-second profile consumed another 0.2844, giving 291.8889 including the profile, with rounding after summation. This is development work on repeated training packets. It neither completes another staged round nor earns a second allocation of compute credit.

The training objective gives the second output seven times the weight of the first. This comparison measures a second external read inside each trained model. It cannot isolate the value of the second neural query or predict a separately trained single-read result. The [fixed mixture](../../../../experiments/icml2027/mixture_followup/README.md) uses different heads from step 4,096 on the original F2 outputs. Keep that comparison separate.

## Throughput and verification

| Reader | Positions/s | Mean GiB/GPU | Min. busy | Min. occupied | Max gap (s) | Complete |
|---|---:|---:|---:|---:|---:|---:|
| Plain | 302,371 | 72.93 | 96.58% | 91.56% | 5.542 | Yes |
| Confidence | 306,772 | 72.99 | 97.64% | 91.64% | 5.037 | Yes |
| Follow | 307,282 | 72.93 | 99.61% | 91.56% | 5.147 | Yes |
| Credit | 306,910 | 72.93 | 99.64% | 91.56% | 5.431 | Yes |

Each window includes the last 128 updates on eight H100s before the evaluation. Positions per elapsed second include gaps between updates. The two minima are across per-device means. Occupancy includes reservations. GPU busy time includes communication. A gap above ten seconds fails coverage.

Two fresh reductions produced identical aggregate files. All prior CSV rows through step 19,200 were unchanged. A separate calculation checked all eight overall and domain means at 408 arm-checkpoint combinations. Frequency-weighted resampling verified 36 simultaneous and 144 domain-specific pointwise intervals. Summary SHA-256 is `d8a7fa6ec59c931b927b46b65148e67035ae6e07f6a270de3945559d3fbb5614`.

These results describe one training seed and the existing 16K development data. Generation quality, independent generalization and distant context use require separate evidence.
