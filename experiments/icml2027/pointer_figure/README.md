# Two pointer distributions with a shared decoder

[Vector figure](pointer-8834.svg) · [Full precision CSV](pointer-8834.csv) · [Study design](../pointer_posterior/DESIGN.md)

![Paired gains for F1 and F2 across four pointer weighting rules at step 8,834](pointer-8834.svg)

**Figure.** Gain is baseline negative log likelihood minus alternative negative
log likelihood in nats per target. Positive values favor the alternative.
Bars are percentile intervals from 10,000 paired document resamples within
domains. All 236 development documents contribute 256 targets each at 16K.
Each of four domains has 59 documents. The training seed is 42.

Both pointers use the same cued decoder and vocabulary projection. One reads
the cued page pair alone. The other reads the alternate pair. The static mix
gives the two resulting distributions equal weight. The posterior starts at
equal odds and updates them after each observed token for the entire suffix.
The reset rule restarts those odds every 32 tokens. Cue only uses the normalized
FP64 scoring baseline, with CPU BF16 neural computation.

The primary F2 comparison favored the posterior over cueing alone by 0.00898
nats per target [0.00440, 0.01519]. The static mix reduced loss even more.
Carrying odds across all 256 tokens failed to outperform either the static mix
or the 32-token reset on both readers. The direct reset versus static comparison
was added post hoc. Both of its intervals include zero.

These are teacher-forced development scores. They leave longer-context recall,
generation quality, runtime cost and variation across training seeds unresolved.

## Reproduce

Run from `experiments/icml2027` with the Python standard library. The first command
checks the files byte for byte. Only the last command writes them.

```sh
python -BS -m pointer_figure.render
python -BS -m unittest pointer_figure.test_render
python -BS -m pointer_figure.render --render
```

[The renderer](render.py) pins the [F1](../pointer_posterior/evidence/f1-8834.json),
[F2](../pointer_posterior/evidence/f2-8834.json) and [paired](../pointer_posterior/evidence/paired.json)
reports. It checks their links, target counts, slot weighting and differences.
The CSV adds five direct F2-minus-F1 contrasts using the paired report’s own
intervals. These rows compare gains and leave the two loss fields blank.
The sign counts refer to document differences with absolute values up to
10⁻¹² counted as ties. The renderer uses aggregate intervals without accessing
the underlying document scores.
