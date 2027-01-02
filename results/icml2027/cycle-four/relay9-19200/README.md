# Comparing four trained readers at step 19,200

[Previous check at 12,800](../relay9-12800/README.md) · [All intervals](TABLES.md) · [Aggregate](summary.json) · [78 checks](trajectory.csv) · [Reproduction](../../../../experiments/icml2027/screen_ingest/README.md)

Each run started with the same flat F2 step 11,778 weights and trained the backbone, pointer and reader together. These runs have now processed **7,549,747,200 additional training positions each**, including repetitions. Each development check uses the same 64 familiar 16K histories and the same 16,384 accepted next tokens.

**Follow had the lowest loss at 2.659557 nats. Credit had the most correct predictions at 8,467 out of 16,384.** Their differences of 0.002206 nats and nine hits are unresolved. Confidence, Follow and Credit each beat Plain on loss and top-one accuracy at this step. The six-comparison simultaneous intervals include zero for every pairing among these three readers on both metrics.

| Reader | Native | After one read | After two | Hits | Accuracy |
|---|---:|---:|---:|---:|---:|
| Plain | 3.481239 | 2.704189 | 2.680681 | 8,379 | 51.141% |
| Confidence | 3.481741 | 2.683820 | 2.663030 | 8,445 | 51.544% |
| Follow | 3.480235 | 2.683036 | 2.659557 | 8,458 | 51.624% |
| Credit | 3.482377 | 2.687316 | 2.661763 | 8,467 | 51.678% |

Loss is in nats per target. The table below compares the second outputs. Positive values favor the first named reader. The paired document intervals use the same resamples across the six alternatives within each metric.

| Comparison | Loss gain [joint 95%] | Accuracy gain in points [joint 95%] |
|---|---:|---:|
| Confidence over Plain | 0.017651 [0.012403, 0.022899] | 0.4028 [0.0897, 0.7159] |
| Follow over Plain | 0.021124 [0.014242, 0.028006] | 0.4822 [0.1348, 0.8296] |
| Credit over Plain | 0.018918 [0.011958, 0.025878] | 0.5371 [0.1770, 0.8972] |
| Follow over Confidence | 0.003473 [−0.001643, 0.008590] | 0.0793 [−0.1997, 0.3584] |
| Credit over Confidence | 0.001267 [−0.003887, 0.006421] | 0.1343 [−0.2017, 0.4703] |
| Credit over Follow | −0.002206 [−0.006760, 0.002348] | 0.0549 [−0.2491, 0.3589] |

![The four reader trajectories through update 19,200](trajectory.svg)

## What changed over the last 6,400 updates?

| Reader | Second-read loss gain [joint 95%] | Extra hits | Loss gain since 12,800 | Mean of later checks | Times lowest |
|---|---:|---:|---:|---:|---:|
| Plain | 0.023508 [0.017088, 0.029928] | +31 | +0.003157 | 2.681220 | 0 |
| Confidence | 0.020789 [0.014511, 0.027068] | +56 | +0.004804 | 2.665793 | 0 |
| Follow | 0.023479 [0.015366, 0.031591] | +67 | +0.004793 | 2.661909 | 16 |
| Credit | 0.025552 [0.017697, 0.033408] | +76 | +0.001634 | 2.662362 | 9 |

These are the 25 checks after step 12,800. The last two columns average checkpoints equally and count the lowest loss at each one. These measurements are correlated. Repeated monitoring, reader selection and training-seed uncertainty lie outside the reported intervals.

Follow recorded the lowest loss at 16 of the 25 most recent checks. Credit led at nine. Their average losses over that stretch differed by 0.000454 nats. An extra external read reduced loss in all four readers by at least 0.0207 nats at step 19,200. These within-model gains are larger than the loss differences among Confidence, Follow and Credit.

The training objective gives the second output seven times the weight of the first. This comparison measures a second external read inside each trained model. It cannot isolate the value of the second neural query or predict a separately trained single-read result. The [fixed mixture](../../../../experiments/icml2027/mixture_followup/README.md) uses different heads from step 4,096 on the original F2 outputs. Keep that comparison separate.

## Throughput and verification

| Reader | Positions/s | Mean GiB/GPU | Min. busy | Min. occupied | Max gap (s) | Complete |
|---|---:|---:|---:|---:|---:|---:|
| Plain | 306,941 | 72.93 | 98.39% | 91.56% | 5.038 | Yes |
| Confidence | 306,400 | 72.99 | 98.76% | 91.64% | 5.040 | Yes |
| Follow | 307,333 | 72.93 | 99.58% | 91.56% | 5.465 | Yes |
| Credit | 306,643 | 72.93 | 99.55% | 91.56% | 6.751 | Yes |

Each window includes the last 128 updates on eight H100s before the evaluation. Positions per elapsed second include gaps between updates. The two minima are across per-device means. Occupancy includes reservations. GPU busy time includes communication. A gap above ten seconds fails coverage.

Two fresh reductions produced identical aggregate files. All prior CSV rows through step 12,800 were unchanged. A separate calculation checked all eight overall and domain means at 312 arm-checkpoint combinations. Frequency-weighted resampling verified 36 simultaneous and 144 domain-specific pointwise intervals. Summary SHA-256 is `605a495b5530986a1c70fd57a2bf1b08aba86bf3bd6cf0e0383388660503316b`.

These results describe one training seed and the existing 16K development data. Generation quality, independent generalization and distant context use require separate evidence.
