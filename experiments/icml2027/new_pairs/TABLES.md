# Predicting beyond continued bigrams

These are two exploratory families on the same constructed interruptions. The neural window is 4,096 tokens in both. A positive gain is the reference minus the first forecast's loss, in nats per supplied target. The 120 reciprocal pairs provide descriptive means. Within each split, joint limits use the 97.5th percentile of the maximum standardized absolute bootstrap deviation for that family. Splits condition on fixed, shared material. Trimming removes up to three largest positive pairs. No donor overlap excludes pairs with a 32-token suffix match to a distractor.

Base pools all earlier successors of the longest matching key among lengths 16, 8 and 4. State adds a posterior over page-exclusive types. Pooled shares the type support but pools the page distributions before updating. Disabled replaces one type expert with base, while removed and exchange rebuild the entire bank. Recent uses calibrated recent memory. Native is the frozen forecast. See the [design](DESIGN.md) for decisions.

## Exact successor pooling

* Copy distance failed.

| Forecast | Overall NLL | Split 0 | Split 1 |
| --- | ---: | ---: | ---: |
| base | 3.2718385 | 3.2937605 | 3.2499164 |
| recent | 3.3241927 | 3.3359530 | 3.3124324 |
| removed_base | 3.3267902 | 3.3386766 | 3.3149037 |
| exchange_base | 3.3268391 | 3.3387440 | 3.3149342 |

| Reference | Gain | Positive / tied / negative | No donor overlap |
| --- | ---: | ---: | ---: |
| recent | +0.0523542 | 77 / 0 / 43 | +0.0523542 |
| removed_base | +0.0549517 | 91 / 1 / 28 | +0.0549517 |
| exchange_base | +0.0550006 | 91 / 1 / 28 | +0.0550006 |

### Split 0

| Reference | Gain | Joint limits | Trimmed | Positive / tied / negative |
| --- | ---: | ---: | ---: | ---: |
| recent | +0.0421924 | [-0.0032850, +0.0876699] | +0.0154229 | 38 / 0 / 22 |
| removed_base | +0.0449161 | [-0.0005445, +0.0903767] | +0.0181928 | 42 / 1 / 17 |
| exchange_base | +0.0449835 | [-0.0004753, +0.0904423] | +0.0182624 | 42 / 1 / 17 |

### Split 1

| Reference | Gain | Joint limits | Trimmed | Positive / tied / negative |
| --- | ---: | ---: | ---: | ---: |
| recent | +0.0625160 | [+0.0276546, +0.0973773] | +0.0385083 | 39 / 0 / 21 |
| removed_base | +0.0649873 | [+0.0301888, +0.0997857] | +0.0410276 | 49 / 0 / 11 |
| exchange_base | +0.0650178 | [+0.0302193, +0.0998163] | +0.0410597 | 49 / 0 / 11 |

## Additional vocabulary state

* Increment failed.
* State distance failed.

| Forecast | Overall NLL | Split 0 | Split 1 |
| --- | ---: | ---: | ---: |
| state | 3.2733774 | 3.2953374 | 3.2514173 |
| base | 3.2718385 | 3.2937605 | 3.2499164 |
| pooled | 3.2743547 | 3.2961366 | 3.2525729 |
| disabled | 3.2743669 | 3.2962939 | 3.2524399 |
| removed | 3.3293232 | 3.3413214 | 3.3173250 |
| exchange | 3.3294130 | 3.3413892 | 3.3174367 |
| recent | 3.3241927 | 3.3359530 | 3.3124324 |
| native | 3.6818718 | 3.7041659 | 3.6595776 |

| Reference | Gain | Positive / tied / negative | No donor overlap |
| --- | ---: | ---: | ---: |
| base | -0.0015389 | 13 / 0 / 107 | -0.0015389 |
| pooled | +0.0009774 | 86 / 0 / 34 | +0.0009774 |
| disabled | +0.0009896 | 23 / 0 / 97 | +0.0009896 |
| removed | +0.0559459 | 95 / 0 / 25 | +0.0559459 |
| exchange | +0.0560356 | 95 / 0 / 25 | +0.0560356 |
| recent | +0.0508153 | 71 / 0 / 49 | +0.0508153 |
| native | +0.4084944 | 119 / 0 / 1 | +0.4084944 |

### Split 0

| Reference | Gain | Joint limits | Trimmed | Positive / tied / negative |
| --- | ---: | ---: | ---: | ---: |
| base | -0.0015769 | [-0.0028365, -0.0003173] | -0.0023143 | 7 / 0 / 53 |
| pooled | +0.0007991 | [-0.0001131, +0.0017114] | +0.0003056 | 41 / 0 / 19 |
| disabled | +0.0009565 | [-0.0003037, +0.0022168] | +0.0002188 | 10 / 0 / 50 |
| removed | +0.0459840 | [-0.0107332, +0.1027012] | +0.0193133 | 44 / 0 / 16 |
| exchange | +0.0460518 | [-0.0106631, +0.1027667] | +0.0193833 | 44 / 0 / 16 |
| recent | +0.0406155 | [-0.0161226, +0.0973537] | +0.0139014 | 32 / 0 / 28 |
| native | +0.4088285 | [+0.2752991, +0.5423578] | +0.3512518 | 60 / 0 / 0 |

### Split 1

| Reference | Gain | Joint limits | Trimmed | Positive / tied / negative |
| --- | ---: | ---: | ---: | ---: |
| base | -0.0015009 | [-0.0028313, -0.0001704] | -0.0022847 | 6 / 0 / 54 |
| pooled | +0.0011556 | [-0.0001538, +0.0024650] | +0.0003802 | 45 / 0 / 15 |
| disabled | +0.0010226 | [-0.0003091, +0.0023543] | +0.0002380 | 13 / 0 / 47 |
| removed | +0.0659077 | [+0.0240771, +0.1077384] | +0.0419998 | 51 / 0 / 9 |
| exchange | +0.0660194 | [+0.0241516, +0.1078871] | +0.0421172 | 51 / 0 / 9 |
| recent | +0.0610151 | [+0.0189952, +0.1030350] | +0.0370700 | 39 / 0 / 21 |
| native | +0.4081603 | [+0.2523362, +0.5639844] | +0.3368741 | 59 / 0 / 1 |

## Work and observed bigrams

| Quantity | Primary bank |
| --- | ---: |
| Typed index bytes, peak | 2,694,772 |
| Typed index bytes, mean | 2,628,400.1 |
| Four-token matches per query, mean | 8.385 |
| Four-token matches per query, maximum | 1,047 |
| Eligible observations | 2,565 |
| Repeated bigrams | 39,236 |
| Strict gains on repeated bigrams over base | 0 |
| Repeated contribution, nats per target | -0.00295324 |
| Other contribution, nats per target | +0.00141435 |

Both contributions use all 61,440 targets as the denominator. Gains smaller than or equal to 10⁻¹² count as ties. The index byte count excludes state, runtime, construction and verification buffers. This measurement does not estimate decoding latency.
