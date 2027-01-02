# Short-key backoff on shared 4K text

[Design](DESIGN.md) · [Replay](README.md) · [Frozen comparison](../shared_stages/evidence/all-11778.json)

The criterion for improvements on every reader was **unmet**. Of the five readers, 4 showed lower loss under the simultaneous intervals, 0 showed higher loss and 1 had an inconclusive result.

Each reader saw the same 3,840 prefix tokens and 256 targets on 16 development texts. Rates are bits per UTF-8 target byte, averaging four within-domain ratios equally. Lower is better. The four students trained for 10B positions. Qwen is the unchanged external reference.

| Reader | Native | Online | Keyed | Fixed backoff | Adaptive |
|---|---:|---:|---:|---:|---:|
| F1 | 1.289796 | 1.157805 | 1.151173 | 1.124942 | 1.115988 |
| F2 | 1.297862 | 1.163145 | 1.154487 | 1.128716 | 1.119841 |
| H1 | 1.327601 | 1.200988 | 1.193326 | 1.166146 | 1.156918 |
| H2 | 1.364050 | 1.218364 | 1.210407 | 1.180349 | 1.170040 |
| Qwen3.5-4B | 0.564480 | 0.563194 | 0.562787 | 0.562043 | 0.562091 |

## Incremental gain over keyed prediction

Positive values favor adaptive backoff. The common 95% radius across five readers is 0.0148045. A lower bound strictly above zero supports lower adaptive loss. A negative upper bound supports higher loss.

| Reader | Gain | Paired 95% | Joint 95% | Adaptive loss | Texts + / − / = | Omit one |
|---|---:|---:|---:|---|---:|---:|
| F1 | +0.035185 | [+0.022844, +0.049168] | [+0.020380, +0.049989] | lower | 15 / 0 / 1 | [+0.031828, +0.040547] |
| F2 | +0.034646 | [+0.022382, +0.049272] | [+0.019842, +0.049451] | lower | 15 / 0 / 1 | [+0.031113, +0.039899] |
| H1 | +0.036408 | [+0.025545, +0.048917] | [+0.021604, +0.051212] | lower | 15 / 0 / 1 | [+0.033193, +0.041360] |
| H2 | +0.040367 | [+0.027430, +0.056110] | [+0.025563, +0.055172] | lower | 15 / 0 / 1 | [+0.036191, +0.046167] |
| Qwen3.5-4B | +0.000696 | [-0.000110, +0.002125] | [-0.014108, +0.015501] | unresolved | 4 / 11 / 1 | [+0.000214, +0.001038] |

## Domain gains and secondary contrasts

Tracking is online minus keyed. Adaptation is fixed minus adaptive. These intervals are pointwise. Each domain has four texts.

| Reader | English | Chinese | Math | QA | Tracking [95%] | Adaptation [95%] |
|---|---:|---:|---:|---:|---:|---:|
| F1 | +0.039661 | +0.051037 | +0.031028 | +0.019013 | +0.006633 [+0.001576, +0.012282] | +0.008953 [+0.004782, +0.013149] |
| F2 | +0.038101 | +0.049086 | +0.030672 | +0.020726 | +0.008658 [+0.002742, +0.016578] | +0.008875 [+0.004798, +0.013194] |
| H1 | +0.034814 | +0.056756 | +0.033523 | +0.020538 | +0.007662 [+0.002433, +0.013803] | +0.009228 [+0.005088, +0.013365] |
| H2 | +0.042528 | +0.057856 | +0.038993 | +0.022091 | +0.007957 [+0.002505, +0.014451] | +0.010309 [+0.005970, +0.015305] |
| Qwen3.5-4B | -0.000363 | +0.001304 | -0.000426 | +0.002270 | +0.000407 [-0.000559, +0.003786] | -0.000048 [-0.000388, +0.000250] |

## F2 relative to Qwen3.5-4B

F2 minus Qwen on identical policies. Positive gaps favor Qwen. All gaps are descriptive.

| Policy | Gap [paired 95%] |
|---|---:|
| Native | +0.733382 [+0.622831, +0.889559] |
| Online | +0.599952 [+0.501140, +0.723690] |
| Keyed | +0.591700 [+0.489980, +0.718330] |
| Fixed backoff | +0.566673 [+0.471097, +0.684913] |
| Adaptive | +0.557750 [+0.465073, +0.672590] |

Keyed gap minus adaptive gap was +0.033950 [+0.022063, +0.047986]. Positive values mean a smaller gap.

## Support and work

Online and keyed share one four-ID lookup. Tracking updates position weights. Only exact misses query the three shorter keys. A vote is a returned posting. Correct support means at least one vote for the observed token after any longest-match filtering.

| Key length | Queries | Active | Votes | Kept | Correct support |
|---|---:|---:|---:|---:|---:|
| 4 | 4096 | 1416 | 4161 | 3065 | 1124 |
| 1 | 2680 | 2171 | 7618 | 7618 | 785 |
| 2 | 2680 | 1060 | 2930 | 2930 | 484 |
| 3 | 2680 | 390 | 823 | 823 | 205 |

Across 2,680 misses, backoff added 8,040 logical queries and 11,371 returned postings. At least one short key was active on 2,171 targets and covered the answer on 900. The index processed 65,472 four-ID entries and 196,512 additional short-key entries including prefix and suffix updates. Counts are per panel, shared across readers. They omit sorting, state arithmetic, validation and model work.

## Prefix checks

Wins and losses compare adaptive with keyed predictions on individual tokens at 1e-12 nats tolerance. Every adaptive sequence mixture starts with half its mass on keyed prediction. Its cumulative loss from reset can exceed keyed loss by at most log(2) nats. This guarantee excludes arbitrary interior spans and the fixed prior.

| Reader | Wins | Losses | Prefixes | Max excess (nats) | Max score error |
|---|---:|---:|---:|---:|---:|
| F1 | 641 | 1530 | 4096 | 0.20780648 | 1.78e-15 |
| F2 | 642 | 1529 | 4096 | 0.20529620 | 2.66e-15 |
| H1 | 626 | 1545 | 4096 | 0.17132736 | 2.66e-15 |
| H2 | 651 | 1520 | 4096 | 0.20437089 | 1.78e-15 |
| Qwen3.5-4B | 383 | 1788 | 4096 | 0.40609635 | 2e-15 |

All comparisons share 10,000 paired resamples of whole texts within domain, recomputing byte denominators. The simultaneous radius uses the 95th percentile of the largest absolute centered primary error. The intervals omit model seed variation and repeated use of these development texts. This 4K diagnostic provides no estimate of distant-context value, learned attention improvement or serving speed.

Aggregate SHA-256 9428bba6bc7bb89b90e02a8a343a67aa88912eca668acde22216d8b1747fcbe3
