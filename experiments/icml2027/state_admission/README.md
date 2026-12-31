# Can staggering make a predictive-state comparison fit?

[Reader recipes](../state_loop/README.md) · [Existing duration model](../stage_outlook/README.md) · [Earlier necessary bounds](../state_cost/README.md)

Consider the middle two widths of a **fresh** 10B-position run per student. A student must finish four intervals in order. Each interval uses eight H100s. Use the current 131K and 262K qualification windows, 180 and 300 minutes respectively. For a continuation, assume the current lower bound of 20 minutes plus 1.05 times the projected optimizer time, rounded up to whole minutes. Hold back 0.1 H100-hour at each admission. Assume one uninterrupted booking per interval with no early releases. The [current continuation policy](../../../scripts/icml2027-cycle-four-follow.py) motivates these durations. The prospective [student review](../state_review/README.md) also allows a pause at a saved step, so this is one specific scheduling scenario. These are assumptions for replaying the present scheduling policy. This analysis neither assigns a quota nor changes a launch condition.

## A lower bound with precedence

Suppose no student's average optimizer throughput, including its qualification measurement, can exceed R positions per second across its eight cards. Interval i with Nᵢ positions therefore costs at least cᵢ = 8Nᵢ/(3600R) H100-hours. Its reservation must be at least bᵢ, the fixed qualification window or the minimum continuation window at R converted to H100-hours. If even that optimistic time exceeds a fixed window or the 48-hour limit, the rate ceiling cannot work. The lower bound discards every setup, replay, validation, teacher and I/O expense beyond what the rate already includes.

List the admissions of any successful uninterrupted schedule in chronological order. At admission j, each earlier interval has either been charged or still holds a reservation. Both quantities are at least its cᵢ. Thus the phase must cover

    max over admissions j of (0.1 + bⱼ + sum of cᵢ over earlier admissions i).

This includes overlapping schedules. Deferring an admission until outstanding reservations close can only reduce the idealized requirement. The abstract minimum is attained by charging exactly cᵢ and releasing the balance before each subsequent admission. This says nothing about actual wall time.

All students have identical lower-bound charges. A state is the sorted list of their completed interval counts. The sum of earlier charges depends only on this state. From each state advance one student, trying every distinct legal next interval. Minimize the maximum of the immediate requirement and the best remaining requirement. There are 70 states for four students and 15 for two. At each ceiling the calculation uses integer positions and exact rational hours. The minimum feasible integer rate follows by monotone search. The result bounds the **fastest required interval or qualification reading**, and is not a minimum average per worker.

## A separate bound allowing pauses

If the first 262K qualification of every student still requires 300 minutes, consider the **last initial 262K admission**. Each student must then have completed 131K. Even if every prior 262K charge could be ignored, the phase must cover all 131K optimizer charges and 40.1 hours for that final booking and slack. With N students and H hours available, the harmonic mean over 131K alone must reach N × 8 × 2³⁰ / (3600 × (H − 40.1)). A phase with at most 40.1 hours cannot accommodate this policy at any finite speed. This weaker bound survives an early release or partial pause. The two-width mean bound also survives because all 10B-position curricula must finish. Neither a different first booking length nor a different phase assignment is modeled here.

## What would change the conclusion?

Run the analysis with all four P1, P2, D1 and D2 students. A second calculation with two students shows the consequence of a single matched pair in isolation. No pair is chosen or authorized by this sensitivity calculation. The two-student case still requires an aggregate 500 credited H100-hours over the five widths. The aggregate floor imposes a separate upper bound on the position-weighted harmonic mean across the full 10B positions per student. A faster segment is compatible with a lower overall mean.

Use only the phase room left after the current comparison closes. Until then, project it from the same closed charges and conditional event model as [the round-four outlook](../stage_outlook/TABLES.md). A projected timeout leaves its arithmetic conditional. The remaining campaign and phase budgets, four-week window, local data and teacher checks, per-run gates, approved recipes and hardware limits must be reviewed independently. The model does not reserve or submit work.

## Reproduce from public aggregates

From `experiments/icml2027` run

```sh
python -BS -m unittest discover -s state_admission/tests
python -BS -m state_admission | cmp - state_admission/frontier.json
python -BS -m state_admission --markdown | cmp - state_admission/TABLES.md
```

The [table](TABLES.md) and [JSON calculation](frontier.json) use the matching public phase snapshot. The latter reports an abstract admission order for each finite bound and the peak at one position/s below the bound, when available. Student numbers are interchangeable in these examples. The test suite independently enumerates all 70 two-student interleavings. This ordering calculation covers the four uninterrupted intervals per student. A pause that returns a partial charge before the next admission breaks this argument.
