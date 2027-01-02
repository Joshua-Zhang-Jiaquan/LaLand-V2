# Can row-local clock and seed reuse speed up a complete D2 update?

## Question and fixed comparison

The [combined path](../combined_device/DESIGN.md) refreshes BF16 decoder weights
from FP32 masters once per serial row and uses captured teacher continuation.
Keep both changes in both arms. The reference executes the original combined
session. The candidate [reuses two clock inputs and one integer seed](../row_clock/README.md)
only during a single row and its backward. Keep the learned clock projections,
all Gaussian draws and their absolute offsets, decoder derivatives, teacher,
vocabulary, state supervision, objective, clipping and AdamW unchanged.
Discard the constants on row exit, including on failure.

Measure one group of eight H100s at 131,072 positions, seed 42, 16 generated
rows and 4,096-position segments. Keep the same two rows per rank, the original
rotating assignments and the final-row synchronization. Use the [strict
policy](../stable_device/DESIGN.md), uncached BF16 autocast and a fresh student
and frozen teacher. Do not access real training rows, checkpoints or evaluation
cases. Each diagnostic receives zero training credit.

## Admission and historical evidence

Both attempts are conditional. Before any release, reconcile the nine earlier
diagnostics, four terminal 10B readers, closures, full cost ledger, pending
commitments, external work, original pool, separate QR7 reservation and
expiry, campaign room and phase caps. Keep all pauses and the standalone
524K hold. Require the lead's review, original billing and allocation policy,
a verified immutable build and an independent operating checkout. Reserve
at most one priority-4 attempt per stage with no automatic retries. Charge
the full allocation even on failure. The host owns scheduler and billing
validation. The device checker cannot infer either from the report.

Pin the prior combined numerical and timing reports, timing manifest, receipt,
closure, release and both invoices before admission. Replay the full prerequisite
chain and require a common release for those two prior reports. Require exact
agreement with the graph control on the complete six-update numerical history,
setup, precision, software and allocation. Compare all 120 timing inputs and
metric records, and the complete states at updates 1, 2 and 120. A missing,
changed or unusable prerequisite blocks both new attempts.

## Numerical comparison

Reserve at most 30 minutes or four H100-hours. The [two-rank CPU check](../clock_updates/README.md)
must reproduce the existing fingerprint and two fresh timing-prefix updates.
Its tiny FP32 teacher cannot exercise captured CUDA continuation. On the
device, independently recompute every teacher target before use. Execute
steps 10,883 and 10,884 in each arm, then restore update one on a fresh
machine and repeat step 10,884. Retain all numerical failures. Require exact
agreement in all five comparisons, including input commitments, unsynchronized
and synchronized gradients, clipping, metrics, parameters and optimizer states.
Check all six updates against the corresponding prior combined candidate states.
A failed, incomplete or inexact witness blocks timing.

Check RNG preservation and coverage on every rank. Expect two rows, 64 initial
decoder calls, 64 reuses, 64 derivatives, 224 projection refreshes, two eager
teacher cuts and 62 continuation replays per rank and update. Check active and
empty vocabulary work against the rotating assignments. Each candidate rank
must observe 128 clock calls per pass and 128 Gaussian visits in total, with
four clock-input and two seed constructions per update. The original 384
constructions follow from the schedule. Six constructions need not improve
wall time because guards cost time and prior waits may overlap useful work.

## Separate timing

Only after the numerical closure and exact witness, reserve up to 120 minutes
or 16 H100-hours on the same new immutable release. Use the [original timing
protocol](../sustained_protocol/README.md) including fresh initialization, 20
warmups with section samples on updates 9–16 and 100 measured updates.
Retain all counters, capacity checks and timing boundaries. Disable duplicate
teacher extraction. Require exact setup, 120 ordered inputs and metrics and
states at 1, 2 and 120 against the prior combined timing. Keep negative results
and reject comparisons with mismatched trajectories.

Report synchronized and elapsed rates, peak memory, variability and paired
section differences. One generated comparison cannot isolate node variation,
qualify another width or student, authorize training, or establish language
quality. A rate increase alone does not resolve the phase budget.
