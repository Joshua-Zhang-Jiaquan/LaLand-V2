# Comparing the two historical pages in an end-to-end reader

[Design](DESIGN.md) · [Aggregate](result.json) · [Quadratic features](../quadratic_read/README.md)

The P2 distance model **did not pass** the split-offset test. The rule requires positive lower bounds on loss saved against both controls and more complete layouts than either. One layout requires all 16 greedy answers. Each panel has 12 layouts.

## Independently trained models

Loss is 96-way next-token NLL in nats. Strict compares only the two answer logits. The gain is control minus distance. Positive values favor the distance model.

| Panel | Model | NLL | Retrieval /192 | Correct /192 | Strict /192 | Complete /12 | Gain [95%] |
|---|---|---:|---:|---:|---:|---:|---:|
| fresh | native | 0.6931965 | 192 | 96 | 96 | 0 | -1.444489 [-1.535698, -1.33969] |
| fresh | additive | 0.6931787 | 192 | 96 | 96 | 0 | -1.444507 [-1.535715, -1.339708] |
| fresh | distance | 2.1376857 | 192 | 94 | 94 | 0 | — |
| common | native | 0.6931966 | 192 | 96 | 96 | 0 | -1.446157 [-1.535893, -1.343531] |
| common | additive | 0.6931787 | 192 | 96 | 96 | 0 | -1.446175 [-1.53591, -1.343549] |
| common | distance | 2.1393539 | 192 | 95 | 95 | 0 | — |
| split | native | 0.6931965 | 192 | 96 | 96 | 0 | -1.448097 [-1.535121, -1.34684] |
| split | additive | 0.6931788 | 192 | 96 | 96 | 0 | -1.448115 [-1.535139, -1.346858] |
| split | distance | 2.1412939 | 192 | 96 | 96 | 0 | — |
| unseen | native | 0.6931965 | 192 | 96 | 96 | 0 | -1.443056 [-1.535269, -1.336932] |
| unseen | additive | 0.6931788 | 192 | 96 | 96 | 0 | -1.443073 [-1.535286, -1.33695] |
| unseen | distance | 2.1362522 | 192 | 94 | 94 | 0 | — |
| distractors | native | 0.6931965 | 192 | 96 | 96 | 0 | -1.459181 [-1.545663, -1.360205] |
| distractors | additive | 0.6931787 | 192 | 96 | 96 | 0 | -1.459199 [-1.54568, -1.360223] |
| distractors | distance | 2.1523780 | 192 | 96 | 96 | 0 | — |

## Interventions on the split panel

Positive values indicate a higher loss after the intervention on the same trained model.

| Trained | Intervention | NLL | Correct /192 | Complete /12 | Intervention − intact [95%] |
|---|---|---:|---:|---:|---:|
| native | no_feedback | 0.6931966 | 96 | 0 | +4.343508e-08 [+1.130598e-08, +7.451859e-08] |
| native | no_memory | 0.6931955 | 96 | 0 | -1.071498e-06 [-1.111197e-06, -1.032671e-06] |
| additive | no_feedback | 0.6931787 | 96 | 0 | -5.683209e-08 [-1.114222e-07, +5.274651e-09] |
| additive | no_memory | 3.9232051 | 96 | 0 | +3.230026 [+3.229637, +3.230437] |
| additive | off | 3.9252728 | 96 | 0 | +3.232094 [+3.232001, +3.232174] |
| distance | additive | 0.7362115 | 96 | 0 | -1.405082 [-1.49174, -1.303981] |
| distance | no_feedback | 2.1412980 | 96 | 0 | +4.087493e-06 [+3.724006e-06, +4.44092e-06] |
| distance | no_memory | 3.8960629 | 96 | 0 | +1.754769 [+1.667005, +1.856893] |
| distance | off | 3.8686068 | 96 | 0 | +1.727313 [+1.639991, +1.828899] |

The native fit comes from the [matched control](../soft_pairs/TABLES.md). All intervals use 10,000 paired draws of whole layouts at seed 42. The same development layouts informed the design. These intervals omit training and selection uncertainty. The generated examples earn no training credit. No held-out benchmarks entered this comparison.
