# Does passage retrieval add information to a stronger forecast?

[Previous passage study](../passage_read/README.md) · [Frozen reference forecasts](../crossed_history/PRIMARY.md) · [Read budget](../passage_trust/DESIGN.md)

## Development question

An earlier passage can help because it contains topical words or because
its opening predicts a particular continuation. These explanations call
for different amounts of memory and computation. Compare selecting four
passages with simply keeping counts. The primary question is whether
selection adds value to RL, the contextual reader with a short neural
window and no archived neural keys.

This study uses the original shifted 64 development histories from
the crossed comparison. The earlier passage study used a different
cut of 240 ordinary histories. Do not subtract scores across these
panels. The documents have been used for method development.

## Matched anchors

Use exactly the pre-emission losses of the original F2 step 11,778,
seed 42, main setting (mid), on positions 16,128 through 16,383
with zero-based indices. Check the parent record and order. Match
all 16,384 losses per path to their prior controls. Do not retrain,
tune or substitute neural traces.

| Path | Frozen forecast |
|---|---|
| C4_16 | Calibrated phrase copy with a 4K neural window and 16K lookup |
| RL | Contextual reader with the same widths using local semantic keys |
| RA | As above, with aligned neural keys from the earlier 12,288 positions |

RA also requires the prior neural computation and 15 MiB of stored BF16
states at width 640. The three anchors define a comparison of existing
systems. Their differences cannot isolate the effect of a single
architectural component. No comparison uses a separate corpus.

## One common change

Before each acceptance, hold fixed the original normalized distribution P.
Combine it with a histogram H using (1 − r) P + r H. Use a uniform prior
on r in {0, 1/128, 1/32, 1/8} with independent causal likelihood updates
per arm and suffix. No mass is removed based on either the current
answer or the parent's candidate list. The original target losses
suffice to score this probability mixture. They cannot recover new
greedy predictions or distinguish the parent's sparse increments.

| Arm | Histogram |
|---|---|
| base | No added read |
| select | Four selected block values with equal weights |
| rotate | The same selected blocks with values shifted by 24 blocks |
| pool | All 48 value halves, with equal weight per token |
| bag | All 12,288 opening tokens, including key halves |
| stop | Select with the earlier prefix budget (plain policy) |

Use the earlier [fixed query](../passage_read/DESIGN.md) on the
opening only, up to four selected blocks and the same 16-position gap.
If selection returns no blocks keep P and freeze that update. Pool
and bag remain active regardless of selection. They are exact count
distributions fixed when the opening is complete. Pool controls which
words were eligible as passage values. Bag measures the value of
keeping an opening-wide frequency table. Both avoid a per-step query.

The stopped arm uses only its own prior weights. It stops before a
lookup if one complete miss could push cumulative excess loss above
log(2). All other mixtures have the log(4) bound. Report query counts
as logical work, including the separately verified stopped decisions.
No speed claim follows from an offline replay sharing computations.

## One paired family

For each anchor compute these five differences, in nats, positive
when the right arm has lower loss. For the first four, both the full
panel and the selected control use identical accepted words.

1. Base minus select.
2. Rotate minus select.
3. Pool minus select.
4. Bag minus select.
5. Select minus stop.

Also compute two interactions. Take contrast 1 on C4_16 minus that
on RL, and contrast 1 on RL minus that on RA. Positive differences
mean that adding a passage helped less on the latter forecast.

Compute a joint 95% band over all 17 effects using 20,000 paired
bootstrap draws of whole histories, 16 within each domain, PCG64 seed
177313 and the maximum standardized absolute deviation. Report
pointwise intervals, wins and mean effects by domain. Report contributions
to contrast 1 by the four prior-occurrence groups after scoring. No
group enters a decision.

Require a nonconstant effect with a positive simultaneous lower
limit to count a gain. Require all of contrasts 1–4 and a gain over
base of at least 0.002 nats before prioritizing selection for the
given anchor. If the simultaneous upper bound on contrast 1 is below
0.002 with nonzero scale, the targeted gain is excluded on this panel.
The stopped reader additionally needs a nonconstant lower limit above
−0.002 on contrast 5 and at least 25% fewer lookups. It cannot replace
the primary path after scoring.

Before accepting a result, check the selected and rotated blocks
against the independent posting-list reference, histogram masses
against exact counts and each prefix likelihood against independent
products to 10⁻⁹. Verify suffix isolation on edits at offsets
0, 15, 16, 31, 32, 123 and 255 of the first history using the same
base inputs through each pivot. Compare prior weights, histogram and
prior losses before the edited token. Run two independent replays and
verify the bands by frequency counts. These development tests cannot
show generalization, reasoning or utility beyond 262,144 positions.
