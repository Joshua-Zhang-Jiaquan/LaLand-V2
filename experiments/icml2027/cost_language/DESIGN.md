# The second read at matched training cost

**31 December 2026, before the first full paired step-9,728 report.** The [ordinary checkpoints](../cycle_four_findings/EVIDENCE.md) show better mean language loss for F2 than F1 at equal positions through 9,600, with slightly different training costs. Reuse the verified seed-42 observations to measure the sensitivity of this conclusion to cost matching. No additional model call or training change is needed. This comparison is exploratory. Earlier equal-position outcomes were already available.

## Costs and checkpoints

Use two clocks separately. The primary clock is the sum of synchronized optimizer-update seconds, multiplied by eight cards. The other is the trainer's recorded cumulative eight-card time, including its internal overhead. Verify all clocks and scores against their original sources. Neither measures total scheduler charges, serving latency, memory bandwidth or inference FLOPs.

Fix the corrected readers' checkpoints at **9,600, 10,240 and 10,752**. The last is the primary point. Within the flat family evaluate F2 versus F1 and within the hierarchical family evaluate H2 versus H1. Retain every pair. Use the ordinary mid-stage 65K training reports at multiples of 128, beginning at 9,088, with a fixed **16K output evaluation** and 4K crop. Each report scores the same 256 documents with 256 terminal targets. Exclude the separate profile and transition gates, all constructed continuation records and all retrieval scores. Do not cross a training stage.

At each corrected checkpoint select the two consecutive single-read observations bracketing its cumulative cost. Use only time to choose them. With identical cost use that observed point. If no bracket exists, report it as missing. Do not extrapolate. When both sides exist, interpolate per-document control loss linearly in time. A clock interpolation is an estimate and carries no model weights. Also report both observed comparisons, the equal-position result, the bracketing positions and time, and the relative overhead at equal positions.

## Contrast and uncertainty

The primary effect is single-read loss minus corrected loss at 16K. Positive means lower corrected loss. Repeat at 4K. Their difference is the extra context gain of the corrected reader. Bootstrap whole documents with paired conditions, lengths and clocks, 10,000 draws at seed 42, separately in each domain and equally weighted across domains. Include first-slot losses as a secondary check.

Use a strictly positive 95% lower bound on the primary time-adjusted mean before reporting a lower interpolated training-cost loss at that point. Call the finding robust to the observed bracket only if **both** observed endpoint contrasts also have positive lower bounds. Adjacent observations do not bound an unobserved score without assumptions about the loss trajectory. An improved loss at matched training seconds does not establish use of longer history. Report these limits and the absence of uncertainty over training seeds, hardware runs and time measurement.
