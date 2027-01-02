# Which way does distant evidence move the forecast?

[Protocol](DESIGN.md) · [Earlier comparison](../source_262/TABLES.md) · [Reproduction](README.md) · [Math](../opening_direction/README.md)

The directional criterion on both sources was **unmet**. The extension to the conditional subset was **unmet**. Both require the intact opening to lower loss against reset and donor on each source. These are two training cases observed before the assigned update. The donor changes domains. Neither case enters model selection.

All three predictions hold positions, exact pages and weights fixed. The pointer and external overlays are off. Reset drops all first-chunk writes. Intact and donor differ in only the first 3,840 inputs, at least 262,145 positions before the targets. The following 256 inputs are shared and can carry boundary effects.

G is the loss saved relative to reset, in nats per target. A is its initial slope under logit interpolation. K is the forward KL cost. G equals A minus K. Positive I minus D favors the intact opening.

## All targets

| Source | Count | G intact | A intact | K intact | G donor | A donor | K donor | G I minus D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 1024 | -0.00025270522 | +0.00010181668 | +0.0003545219 | +0.00077286904 | +0.0011615599 | +0.00038869088 | -0.0010255743 |
| B | 1024 | +0.00053654953 | +0.00097286394 | +0.00043631441 | +0.00023044268 | +0.00066585027 | +0.00043540759 | +0.00030610685 |
| Equal mean | 2048 | +0.00014192216 | +0.00053734031 | +0.00039541815 | +0.00050165586 | +0.00091370509 | +0.00041204923 | -0.0003597337 |

- Source A shows positive slope, full change overshoots.
- Source B shows lower loss.

## Targets absent from both openings

Condition the vocabulary on IDs absent from both openings. Other targets contribute zero. Keep the denominator at 1,024 per source. This score cannot be read as unconditional NLL. The two-source sign check was unmet.

| Source | Count | G intact | A intact | K intact | G donor | A donor | K donor | G I minus D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 223 | +1.6576784e-05 | +9.5254207e-05 | +7.8677422e-05 | +0.00027129413 | +0.000360053 | +8.8758873e-05 | -0.00025471734 |
| B | 441 | -0.00012438879 | +7.4580796e-05 | +0.00019896959 | +0.00087802321 | +0.0010809404 | +0.00020291718 | -0.001002412 |
| Equal mean | 664 | -5.3906003e-05 | +8.4917501e-05 | +0.0001388235 | +0.00057465867 | +0.0007204967 | +0.00014583803 | -0.00062856467 |

- Source A shows lower loss.
- Source B shows positive slope, full change overshoots.

The sign analysis concerns a shared scalar step in the measured output direction. An internal state change can alter that direction. The conditional analysis rules out directly copying a correct ID from the two exchanged spans. It cannot rule out local copying or related vocabulary.

## Checks and work

The private replay verified exact recent writes, fixed pages, disabled linear paths, the additive FP32 reconstruction, and the fixed first-window controls. The earlier unforced reader supplies an additional likelihood check wherever its pages match the translated short route.

| Earlier predictions matched | Intact | Donor |
|---|---:|---:|
| A | 992 | 1024 |
| B | 1024 | 992 |

Maximum per-target identity discrepancy 4.86e-15 nats. Minimum KL 0 nats including zero-filled sites.

7,979,520 prefill positions, 7,979,520 positions checked through archived page writes, 66 suffix decodes, 6 future label interventions and 6,144 vocabulary rows in 96 tiles. Each source has four overlapping histories. No confidence interval or population inference.

Aggregate SHA-256 c32e24ec52a0c6152c19f4f49e21d670dd530c56493283dd3a376d1de0b16ecb
