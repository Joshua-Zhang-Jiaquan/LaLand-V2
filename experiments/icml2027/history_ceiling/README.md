# How many targets can see more than 262,144 prior tokens from one record?

[Tables by source and domain](TABLES.md) · [Calculation and proof](DESIGN.md) · [Aggregate evidence](summary.json)

**Only 68,056 out of 805,306,368 ordinary targets (0.00845%) in the scheduled
524,288 stage qualify.** They come from two records. Even repacking the
whole records selected across all stages could supply at most 4,667,568
(0.57960%). Allowing **every** size-admitted length in the 540 contributing
groups raises that ceiling to 6,700,783 (0.83208%). Math supplies 6,345,018
of that optimistic total. QA supplies zero. This is one reader's scheduled
exposure. It says nothing about whether the training stage has run.

The largest ceiling includes lengths that may be duplicate, excluded,
already used elsewhere or otherwise ineligible. The analysis covers only
the indexed groups originally used by the 110 ordinary training releases.
The results establish neither corpus-wide scarcity nor available training
supply. A record identifier also cannot establish that its contents form
a coherent document or require distant context to predict the next token.

## Counting rule

Only consecutive positions within the current segment contribute
to the history. At the strict threshold the first
262,145 positions in each segment earn zero. The inclusive threshold in
[the earlier audit](../continuity/README.md) counts 68,058. At 524,288
positions a row can contain only one segment that clears either threshold.

The [source inventory](../parent_lengths/README.md) also reports
uncapped counts across the original records. An oversized record needs a
new history when it crosses a row boundary. We charge for that history
each time and preserve domain quotas. **Once** permits at most one
productive segment per record. **Split** permits several nonoverlapping
segments with independent histories. The scheduled count is unchanged
under either rule because its already assigned pieces fit. The 256-target
block column maximizes disjoint blocks separately. Their histories can
overlap and the counts cannot be treated as independent cases.

All rows in the first table describe alternatives. Discarded suffixes
are part of selected records. Other lengths are the size histogram left
after subtracting selected records. Even reaching an illustrative 1%
would need at least six additional full-width records beyond the optimistic
inventory when using one productive full row per new record. This is a
lower bound in full-row equivalents. Longer records could supply multiple
such rows. The fractions are planning illustrations.

## Implication for the next comparison

Keep the current schedule fixed. Separate packed language modeling and
injected retrieval from natural long-document evidence. For any future
data addition, secure independent source families across domains before
choosing windows. Reserve whole families, verify actual offsets and record
continuity, then compare the same suffix after full, cropped and
length-matched unrelated histories. Report source counts, losses, and cost.
Preserve a distinction between retrieving an exact span and benefiting on
targets whose surface form is absent from the distant text.

## Verification

From `experiments/icml2027`, the first two commands check public counts and
the allocation method. The small-instance optimizer independently enumerates
feasible segment lengths, repeated use and domain quotas. Only the last
command requires access to the registered training metadata. It reads no
token content and writes no new pack.

```sh
python -BS -m history_ceiling.verify | cmp - history_ceiling/TABLES.md
python -B -m unittest discover -s history_ceiling/tests
python -B -m history_ceiling.run --pilot "$PILOT" | cmp - history_ceiling/summary.json
```
