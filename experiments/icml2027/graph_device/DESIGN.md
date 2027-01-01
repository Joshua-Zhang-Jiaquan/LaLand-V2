# Does the decoder replay gain survive a full D2 update?

## Decision and limits

The [component trial](../unit_summary/TABLES.md) reduced isolated decoder
time from 265.24 to 88.33 ms per call. The workspace alternative saved
only 1.1% on vocabulary time. Test **only decoder replay** within the
[strict D2 student](../stable_device/README.md). Preserve the ordinary
vocabulary loss, alignment, prefix state, arithmetic policy and exact
order of generated inputs. No learned weights carry over. No training
data, development rows, held-out evaluation, model selection, training
credit or production launch enters either diagnostic.

Each diagnostic needs a separate review, a fresh, empty attempt folder,
a verified immutable release and a new scheduler receipt. The original
four students must remain closed. Authenticate the successful component
receipt and bill before arithmetic. Require both worker and accounting
checks to agree that no other original work is committed. Respect the
separate QR7 reservation and its expiry. Use one eight-H100 worker at
priority 4, seed 42, up to 30 minutes for arithmetic, and a separate
120-minute limit for timing. Charge actual elapsed allocations in the
diagnosis pool, including any unsuccessful or interrupted work. No
automatic relaunch. A successful scheduler status alone is insufficient.

## Fixed computation

Retain the [generated rows](../generated_step/ROWS.md), fresh teacher,
global batch of 16 and all optimizer settings of the strict comparison.
Each of eight ranks processes two 131,072-position rows, one at a time.
The first row uses no gradient synchronization. Segment length is 4,096.
The [replay adapter](../replay_row/README.md) keeps detached final states
in the original row and stages one graph derivative per segment.
Require two rows, 64 initial evaluations, 64 reused outputs and 64
derivative calls per rank per integrated update. Refresh graph inputs
even if adjacent segments have identical metadata. Rebuild the graph
after restoring a checkpoint. Keep the default stream and all eight
devices. Apply the same deterministic settings on both paths.

After single-process CPU tests and independent two-rank restart replays,
repeat the isolated kernel checks and full [six-update comparison](../stable_device/DESIGN.md).
The control is now the previously measured state_device implementation.
The candidate adds replay. Save and restore each first update. Compare
the two second updates of each path and both cross-path updates,
including the restored candidate against the uninterrupted control.
Verify every local gradient inventory, synchronized gradients before and
after clipping, weights, optimizer moments, scalar metrics and memory.
Retain the existing numerical intervals and exactness flags. Publish
a negative result even if the scheduler reports success. For this
optimization require all five comparisons to be exact before timing,
including the same first two update states as the prior strict worker.

## Timing and interpretation

Only a separate allocation of the same immutable implementation may
time a passing candidate. Use the [unchanged rule](../sustained_protocol/README.md)
for 20 warmup updates and 100 measured updates. Preserve checkpoints
of the numerical state at counts 1, 2 and 120 in the form of digests.
Retain the original coarse clock on counts 9–16. No nested profiling
instrumentation or reusable vocabulary workspace is active.

Compare the synchronized rate with the [prior 78,518 positions/s](../stable_device/TABLES.md).
Report the ratio, wall rates, per-update difference, allocator and board
peaks and all timing checks. Compare all available state digests and
training metrics with the earlier run. Distinct allocations can differ in
host load, temperature and clocks. A within-job interval captures no
between-job uncertainty. The 131,558 positions/s marker is a necessary
zero-overhead 131K target for four equal-rate students under the current
account. Uniform speed of at least 169,454 positions/s is needed even for
the bill alone across both middle widths. Recompute all actual holds
before considering any feasible roster. One student at one width cannot
qualify a 10B run or establish any language improvement.
