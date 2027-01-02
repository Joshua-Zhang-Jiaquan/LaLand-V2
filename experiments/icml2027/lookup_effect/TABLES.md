# Does calibration change the value of earlier text?

[Design](DESIGN.md) · [Method](README.md) · [Original calibration comparison](../calibrated_cache/TABLES.md)

F2, seed 42, 240 development documents and 61,440 targets. The neural input stays at 4K. A denotes original adaptive prediction, C uses calibrated rates, and F uses constant rates with C’s pooling.

Crop and swap rows subtract intact loss from control loss. The C minus A and C minus F rows compare those effects directly. Positive differences favor C for the two intact rows.

| Contrast | Nats per target | Joint 95% | Unscaled 95% | Pairs + / − / = |
|---|---:|---:|---:|---:|
| crop A | +0.0534505 | [+0.0178756, +0.0890254] | [+0.0259642, +0.0809367] | 87 / 33 / 0 |
| crop C | +0.0578431 | [+0.0211597, +0.0945265] | [+0.0303568, +0.0853293] | 87 / 33 / 0 |
| crop F | +0.0521674 | [+0.0188121, +0.0855226] | [+0.0246811, +0.0796536] | 84 / 36 / 0 |
| crop C minus A | +0.0043926 | [-0.0010028, +0.0097880] | [-0.0230936, +0.0318788] | 72 / 48 / 0 |
| crop C minus F | +0.0056757 | [-0.0002577, +0.0116092] | [-0.0218105, +0.0331619] | 65 / 55 / 0 |
| swap A | +0.0561796 | [+0.0206164, +0.0917428] | [+0.0286934, +0.0836658] | 94 / 26 / 0 |
| swap C | +0.0634515 | [+0.0268146, +0.1000884] | [+0.0359652, +0.0909377] | 96 / 24 / 0 |
| swap F | +0.0560086 | [+0.0227044, +0.0893128] | [+0.0285224, +0.0834949] | 93 / 27 / 0 |
| swap C minus A | +0.0072718 | [+0.0018252, +0.0127185] | [-0.0202144, +0.0347581] | 84 / 36 / 0 |
| swap C minus F | +0.0074428 | [+0.0014465, +0.0134391] | [-0.0200434, +0.0349291] | 71 / 49 / 0 |
| intact F minus C | +0.0332123 | [+0.0178131, +0.0486114] | [+0.0057260, +0.0606985] | 69 / 51 / 0 |
| intact A minus C | +0.0355954 | [+0.0240035, +0.0471873] | [+0.0081092, +0.0630816] | 105 / 15 / 0 |

The joint critical value is 2.583621. The two bands use the same 10,000 within-domain resamples of 120 reciprocal pairs. The first divides centered errors by each contrast’s fixed bootstrap standard deviation. The other uses a common absolute radius.

## Domain means

| Contrast | English | Chinese | Math | QA |
|---|---:|---:|---:|---:|
| crop A | +0.0807613 | +0.0455435 | +0.0398873 | +0.0476097 |
| crop C | +0.0824091 | +0.0548356 | +0.0376687 | +0.0564588 |
| crop F | +0.0764388 | +0.0489663 | +0.0363586 | +0.0469059 |
| crop C minus A | +0.0016478 | +0.0092921 | -0.0022186 | +0.0088491 |
| crop C minus F | +0.0059703 | +0.0058694 | +0.0013102 | +0.0095530 |
| swap A | +0.0836039 | +0.0485815 | +0.0428899 | +0.0496431 |
| swap C | +0.0885352 | +0.0604710 | +0.0444079 | +0.0603918 |
| swap F | +0.0806805 | +0.0526493 | +0.0406794 | +0.0500254 |
| swap C minus A | +0.0049313 | +0.0118894 | +0.0015180 | +0.0107487 |
| swap C minus F | +0.0078547 | +0.0078217 | +0.0037285 | +0.0103664 |
| intact F minus C | +0.0272095 | +0.0478412 | +0.0181336 | +0.0396648 |
| intact A minus C | +0.0269689 | +0.0619881 | +0.0193458 | +0.0340788 |

This follow-up was specified after seeing the means. It preserves all original decisions. The comparison with F holds pooling fixed but bundles rate priors with online adaptation. None of the histories extends beyond 16K.
