# F2 cueing and prefix swaps at step 8,954

[Vector figure](repair-8954.svg) · [Paired estimates and 95% intervals](repair-8954.csv)

![Loss against the 4K reference, recovery from cueing and sensitivity to swapped prefixes](repair-8954.svg)

**Figure.** Exploratory CPU BF16 replay of one F2 checkpoint trained with seed 42.
The 40 packed development rows form 20 reciprocal pairs. Each contributes 256
scored targets. The 320 blocks contribute 320 first slots and 9,920 later slots.
Loss is negative log likelihood in nats per target. Bars use the reported paired
95% intervals from 10,000 draws. The panels answer different questions.

- **A.** On original prefixes, gain is the 4K loss minus each condition’s loss.
  The full-state control retains the 65K state and uses the local addresses.
  Cued 65K gain was −0.00138 with interval [−0.00605, +0.00212]. An advantage
  over 4K remains unproven.
- **B.** At 65K, recovery is native loss minus cued loss. The mean reductions
  were 0.02819 on original prefixes and 0.02496 on swapped prefixes. Both later
  slot intervals favor cueing. Both first slot intervals include zero.
- **C.** Sensitivity is swapped loss minus original loss. Positive values favor
  the original prefix. Both overall intervals include zero. The lower bound for
  the cued estimate is close to zero at −0.00004435. On first slots, the reported
  paired change in sensitivity from native to cued was −0.02328
  [−0.04546, −0.00270]. This comparison is exploratory.

The [coverage report](../donor_65/coverage.json) identifies only two ending source
members extending beyond the 4K cutoff. Packed rows provide limited evidence about
continuous 65K documents. The intervals describe uncertainty within these pairs
and omit variation across training seeds.

## Reproduction

From `experiments/icml2027`, run the following commands with the Python standard
library. The first checks both files byte for byte. Only the last writes them.

```sh
python -BS -m repair_figure
python -BS -m unittest discover -s repair_figure/tests
python -BS -m repair_figure --render
```

[The reader](records.py) pins the [prefix replay](../donor_65/evidence/f2-8954.json),
the [cueing replay](../cued_65/evidence/f2-8954.json) and coverage by SHA-256.
It checks parent and checkpoint identity, domain means, slot weighting and
contrast arithmetic. The CSV keys identify the original entries under
`results.effects` and `results.contrasts.live`. All difference intervals come
directly from those entries. The 4K reference has empty contrast fields.
Four supplemental rows retain the measured change in sensitivity by slot group
and the overall local-address loss minus cued loss. The plot gives no intervals
for differences between slot groups.
