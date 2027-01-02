# Which target positions account for the sparse language gains?

This is a descriptive decomposition after seeing the
[ordinary comparison](../ordinary_backoff/TABLES.md). Freeze the cuts before
looking at any breakdown. Use only the final seed-42 F2 development capture
at 11,778, the same exclusion of 16 shared sources, 60 documents per domain,
256 causal targets each and the original exchange partners. Pin the parent
aggregate at `e9157f750b73beb7f5d9ef2ec55fd094433dba87ebd23ea12918431d61057db3`.
Keep its exact accepted-ID order, native 4K losses and sparse policies. The
4K and 16K sparse histories begin 3,840 and 16,128 IDs before the first
target. No lookup or forecast sees the target before observation.

## Accounting

For each target subtract the right loss from the left, in nats. Retain the
two native 4K to adaptive differences, one for each sparse width. Also
reconcile the parent's keyed 4K minus adaptive 4K, adaptive 4K minus
adaptive 16K and exchanged minus intact 16K differences. Native 16K has
only document means. Never assign them to individual targets.

Partition each signed difference by the **right** predictor. These are
separate exhaustive margins. Within each margin divide the sum of
differences in each group by the entire target count. Include zeroes.
Report pooled and four domain aggregates only.

* Four-ID posting, four-ID miss with active shorter keys, or no posting.
  The four-ID gate includes every nonempty row, even a wrong continuation.
* If the true ID receives a direct extra vote, report the longest winning
  key that supplies it (one, two, three, or at least four). Count only
  the longest ties among four-ID postings and use every active shorter
  channel on a miss. Retain multiplicities in the predictor. Count each
  target once. This describes overlap and cannot allocate credit among
  jointly active lengths.
* For each supported target take its newest voting successor position
  across all eligible votes. Report the earlier opening separately from
  the local fragment starting 4,096 IDs from the end, including targets.
  Split local distances at 32 and 256 IDs back from the current prediction.
  A successor in the local fragment may have a key spanning the join.
  For unsupported targets distinguish IDs elsewhere in that visible prefix
  from IDs absent from it. An earlier ID alone need not be a valid continuation.
* For the two history comparisons split support into both, intact only,
  control only or neither. Also split by whether the **current prediction
  inputs** agree. Compare ordered winning absolute positions and IDs on a
  four-ID hit, otherwise per-channel empirical ID distributions. Ignore
  discarded matches and clipped lengths that leave the winners unchanged.

## What is carried over?

Use an ordered identity at each target. Let C be the actual control loss,
I the right predictor loss and X the loss from the same current intact
lookup with the control's pre-observation state. Then

    C − I = (C − X) + (X − I).

For the two history comparisons rebase local postings into the original
16K coordinates, including inherited position credit. Carry the control
online odds, keyed state and short posterior into this single calculation.
Discard its update. C − X changes only current inputs. X − I accounts for
previous observations at fixed intact inputs, including interactions. If
current inputs agree C − X must vanish. A prior difference can come from
availability, identity or order of older candidates. It need not demonstrate
a useful distant match at the current step.

For native 4K to either adaptive policy X uses the same current lists
with all sparse states at initial values. For keyed to adaptive 4K use
the parent's fixed-prior 4K short mixture as X, preserving keyed history.
These are arithmetic allocations. No additional policy is advanced,
selected or scored as a new system.

Require reconciliation with every available parent sparse mean, domain
contrast, first/later contrast and lookup total. No refitting, inference,
resampling, uncertainty test, selection, new success rule or sealed data.
Partitions use the observed ID after prediction. They do not identify
a deployable routing rule, neural copying, independent effects of sources,
new language capabilities or behavior past 16K.
