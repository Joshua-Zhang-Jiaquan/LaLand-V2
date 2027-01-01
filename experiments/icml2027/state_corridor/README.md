# Can a fresh predictive-state round fit the remaining hours?

[Generated tables](TABLES.md) · [Four students](../state_loop/README.md) · [Admission model](../state_admission/README.md)

**Keep training on hold.** No rate here is a measurement. The first generated D2 diagnostic passed two of five numerical checks. A rate study requires a separate successful requalification. Even then a 131K D2 observation alone cannot qualify other students or widths. [The candidate](../state_device/README.md) covers 131K and longer.

The proposed round trains P1, P2, D1 and D2 from fresh starts at seed 42. A smaller P1/P2 comparison would isolate a second residual transition at fixed conditioning, omitting the DDIM comparison. It needs a revised roster review and its own profiles. [Matrix counts](../predictive_work/TABLES.md) give no reason to assume a major speed gain by dropping DDIM. Only the number of students is halved.

## Accounting boundary

Start with the [QR7 account](../qr7_account/README.md), retaining all its transfer holds. Reconcile [the first failed bill](../stable_account/README.md) once in diagnosis and the enclosing campaign. Its 397 seconds on eight cards earn zero credit and leave all three training pools unchanged. Later attempts are outside this snapshot. No borrowing, prior-round credit, deliberate slowing or credit for waiting, replays or lost work.

Each student needs 10B physical positions. Screen covers 4,631,290,880 at 16K including the short final update and 2,147,483,648 at 65K. Finalist covers 131K and 262K. Reserve covers 524K. Each of these last three widths adds 1,073,741,824 positions. Eight cards convert 450 worker seconds to one H100-hour. R counts useful positions per worker second during synchronized updates, including the teacher.

## Necessary rates and sufficient middle bookings

Use [the historical cost scenarios](../stage_outlook/README.md) as hypotheses. A late interval with P positions costs V/R + T seconds, with V including 5% or 15% extra variable work, two replay updates and a 2.2-update tracing allowance on openings. T covers startup, saves and development. Screen uses just the variable percentage and ignores fixed costs, replay and reservations. Its minimum harmonic rate and the split 65K rates are optimistic necessary limits. The 16K and 131K anchors are independent examples. The slower 262K column instead sets its rate to 80% of the 131K rate.

For n identical students and M finalist hours left, equal rates across both middle widths must reach n ΣV / (450 M − n ΣT) just to pay the bills. Model one uninterrupted booking per interval. Keep 180 and 300 minutes for the first 120 updates at each width. The 392- and 136-update continuations have minimum and preferred windows of 20 + 1.05 D and 45 + 1.45 D minutes, rounded up, for D optimizer minutes. Fit holds use the larger of minimum and modeled duration rounded up. Preferred holds request the full preferred duration. Both must finish within the preferred window and 48 hours.

The [ordering search](../state_admission/__init__.py) minimizes peak prior charges plus a new hold and 0.1 hour slack over all legal interleavings. The code relaxes only the continuation upper window during monotone search and verifies it at the resulting threshold. That integer is sufficient **only for the middle phase** at those exact modeled rates, allowing serial closure before each new booking. Lower integers fail under the same assumptions. The redo column deducts four additional paid finalist hours up front with zero credit. This is a hypothetical loss, separate from the diagnostic. Pauses, revised windows or an unfinished allocation require a fresh ledger review.

## The 500-hour floor imposes upper bounds too

For screen room S and extra fraction e, credited hours cannot exceed S/(1+e). Middle credit cannot exceed (450 M − n ΣT)/(450 min(V/P)). This relaxation allows unequal rates by charging every useful second the smallest overhead multiplier. Subtract both maxima from 500 to get minimum required reserve credit L. The position-weighted harmonic mean at 524K must then be at most n × 2³⁰/(450 L). The 120-update opening independently has to fit 510 minutes. The cushion column requires 1.10 times its modeled duration to fit.

The last eight updates could run at a different rate. Suppose each 120-update opening has the same rate as its measured 100-step profile after warmup. At profile rate q, let B be the preferred tail booking in seconds. Even using the entire booking for eligible work gives at most

    (P_open / q + max(0, B − T_tail) P_tail / V_tail) / 450

hours per student. This cap decreases with q. The profile column gives the largest common integer q consistent with L under that relaxation. An empty tail window cannot prove completion. With illustrative overhead, two openings at 57,000 each leave at most 490.615 total credited hours. Higher overhead rules out a pair under these booking assumptions. Even for four, a constant 524K rate at higher overhead misses the tail window. For D tail optimizer minutes it needs 55 + 1.4 D minutes against at most 46 + 1.45 D, with D below 26 after qualification.

Passing a bound never establishes all-width feasibility. Recheck actual charges, measured profiles, gate outcomes, release, teacher, queue delays, campaign deadline and shared capacity under the [student review](../state_review/README.md). A fast result that leaves too little genuine credit calls for plan review.

## Reproduce offline

From `experiments/icml2027` run

```sh
python -BS -m unittest discover -s state_corridor/tests -v
python -BS -m state_corridor | cmp - state_corridor/TABLES.md
```
