# What does searching older pages buy?

[Paired estimates](paired.json) · [All models](README.md) · [Which targets are reachable](../../../experiments/icml2027/region_bound/README.md)

At 268,435,456 training positions, the recent-page reader had lower ordinary text loss. The lexical reader recovered 235 more linked answers. Their training rates differed by less than 0.2%. We do not yet know the difference at the same serving cost or after longer training.

| Screen | 16K NLL | 4K minus 16K NLL | Linked causal NLL | Exact linked answers | Net key recoveries | Positions/s |
|---|---:|---:|---:|---:|---:|---:|
| [S15 recent](s15-recent-s42.json) | 7.0390 | −0.0035 | 6.8280 | 0/512 | 0/40 | 420,940 |
| [S16 linear only](s16-linear-s42.json) | 7.4701 | −0.0011 | 6.9172 | 0/512 | 0/40 | 421,905 |
| [S17 lexical](s17-lexical-s42.json) | 7.0744 | −0.0117 | 3.0222 | 235/512 | 4/40 | 421,739 |

S15 and S17 have 199,690,785 parameters each. Their recipes differ only in historical page selection and the run identifier. They share the diffusion decoder, hierarchical model, additive memory with count adjustment, surviving-mass correction and 64-dimensional pointer. Both omit router supervision. S16 removes the pointer as well as the historical search. Its aggregate does not report a subtraction audit because it never subtracts selected history.

| S17 minus S15 | Difference | Paired 95% interval |
|---|---:|---:|
| Ordinary 16K NLL in nats/token | +0.0354 | [+0.0066, +0.0648] |
| Linked causal NLL in nats/token | −3.8058 | [−4.0787, −3.5251] |
| Exact linked answers in percentage points | +45.90 | [+43.75, +47.85] |
| Net key recoveries in percentage points | +10.0 | [+2.5, +20.0] |

The four text point estimates rose by 0.0011 in English, 0.0502 in Chinese, 0.0253 in mathematics and 0.0652 in QA. The 10,000 paired draws preserve document groups. These pointwise intervals describe a single seed and development sample.

S17 recovered 122 spans and 113 updates, with zero indirect or arithmetic answers. Its 40 intact single-key targets were all in selected regions. Net correct counts were only 1/20 in English and 3/20 in Chinese. The other two readers could not select the evidence region on this panel. Reaching an evidence region and generating the right answer remain separate problems.

Keep distant access as a candidate for precision-sensitive requests. Check whether it can be used selectively without increasing ordinary loss. The [earlier joint rule](JOINT.md) and the [singleton diagnostic](DIRECT-MATCH.md) use this development sample and do not enter the registered ranking.
