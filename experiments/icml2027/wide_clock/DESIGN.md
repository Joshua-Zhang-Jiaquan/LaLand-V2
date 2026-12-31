# Does a second read still earn its training cost at 131K?

Registered on 31 December 2026 from `d5ce96d` before the later ordinary points.
This development analysis repeats the [65K method](../cost_language/DESIGN.md)
at a new training width. Earlier results and partial 11,008 observations were
already known. It has no effect on training or checkpoint promotion.

## Observations and cost

Fix F2 versus F1 and H2 versus H1 at corrected-reader steps **11,136**
(interim) and **11,264** (primary). Use only the consecutive ordinary saves at
11,008, 11,136, 11,264 and 11,392 trained at 131,072. Require a verified
`wide_language` four-reader aggregate and matched original reports at each
point used. Never use a profile, a boundary or a different width as a control.
The outcome is the same 256 ordinary development suffixes of 256 tokens, scored
at 16,384 and 4,096 with no retrieval or constructed examples.

Use two separate cumulative clocks through the recorded update, starting at
step one. Primary cost is the sum of synchronized update seconds times eight
H100s. Sensitivity uses the recorded cumulative trainer H100-hours, which
include internal overhead. Check the retained training prefix against boundary,
sidecar and ordinary evidence. Exclude the pruned suffix from interrupted work.
Neither clock measures scheduler charges, total experiment cost or inference.

For each clock, fix the corrected reader and take the nearest consecutive
single-read observations bracketing its time. Use an exact match directly.
Start with the complete grid from 11,008 through the target. Extend by 128 only
as needed by the clocks and as complete observations become available. Report
unavailable brackets, distinguishing a pending continuation, a cost before
the first save and exhaustion of the stage. Never extrapolate. Report the
equal-position comparison and overhead, the observed bracket with costs and
positions, and a per-document linear interpolation in time. This estimate
has no associated checkpoint.

## Estimands and limits

The primary contrast is single-read minus corrected 16K NLL in nats per target.
Repeat at 4K and report the 16K contrast minus the 4K contrast as the additional
context gain. Repeat these comparisons for the first slot of each 32-token block.
Compute paired differences before a shared bootstrap of whole documents,
10,000 draws at seed 42 with 64 documents drawn within each of four equally
weighted domains. Report means, domain means and 95% percentile intervals.

A strictly positive lower limit on the interpolated 16K contrast supports
lower estimated loss at that clock. Require positive lower limits at **both**
observed bracket endpoints to call that comparison robust to the endpoint
choice. Neither observed endpoint bounds the intervening trajectory. These
intervals condition on one training seed, the reused development panel and
the recorded clocks. They omit timing and trajectory uncertainty and do not
account for repeated analyses. This comparison cannot establish use of
history beyond 16K.
