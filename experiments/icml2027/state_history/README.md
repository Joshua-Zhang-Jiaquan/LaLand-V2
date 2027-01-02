# Does the middle of the student round fit?

[Updated estimate after both combined runs](COMBINED.md) · [Full timing comparison](../combined_device/TABLES.md)

[Recomputed comparison](TABLES.md) · [Historical receipts](../boundary_snapshot/evidence) · [Roster assumptions](../state_three/README.md) · [Admission review](../state_review/README.md)

The four earlier readers averaged **24.28 minutes per reader** in billed time outside credited updates at 131K and 262K. Carrying those gaps forward gives a common booking threshold of 200,519 positions/s for four students, versus 177,809 with zero overhead and 256,554 under the illustrative assumptions. Fitting a 131K D2 observation to one stage leaves the remaining rates unknown. These calculations grant no training credit or approval.

## What was observed

The [stage account](../stage_account/evidence.json) and all 32 boundary receipts are pinned. The set digest hashes the concatenated lines of `sha256sum` for the JSON basenames in byte order, including two spaces and a newline on each line. The [ledger verification](../stage_account/__init__.py) checks the four final reader histories and their accepted gates. For each interval the ledger entry and boundary must also refer to the same preceding checkpoint. We start after the 65K recovery and stop at step 11,650.

For each reader and stop, subtract `interval.seconds` from `billed_ms / 1000`. The former sums the recorded update durations. Both clocks measure seconds on one eight-H100 worker. Divide by 450 to convert to H100-hours. The mean of the four per-reader sums is exactly 1,456.659979574186125 seconds **at the precision of the published receipts**. This includes whatever elapsed outside the credited clock, potentially startup, restart checks, tracing, development, saving and timing differences. The receipts cannot apportion these causes. Reducing avoidable stalls requires separate measurements with the same required checks.

## Three conditional costs

Each interval costs V/r + T seconds at synchronized optimizer rate r. The four intervals have 120, 392, 120 and 136 updates of 16 rows. Both widths contribute 2³⁰ positions per student.

- **Zero** uses the useful positions for V and zero for T.
- **Historical** uses the same V and the four mean gaps for T. This treats each entire residual as fixed across students and rates. Replay may scale with update duration and the new teacher may change the gap. Adding a second replay charge would count some work twice.
- **Illustrative** uses the existing [forecast](../state_three/__init__.py) with 5% extra variable cost, two replay updates per interval and 2.2 more update equivalents per opening. Its fixed allowances total 62 minutes per student.

The [fitted schedule](../state_mixed/README.md) uses 50,692 worker seconds in finalist. Openings hold 180 and 300 minutes. Continuations must cover their forecast bill and at least 20 + 1.05D minutes within a preferred maximum of 45 + 1.45D, capped at 48 hours. Round up to whole minutes. D is projected optimizer minutes using the same rate as the width profile. We reuse the original solver under a private binding, one uninterrupted attempt per interval. Tests independently enumerate ordered prefix states at each reported minimum and the preceding integer rate.

The peak is the largest sum of earlier bills, the next hold and 45 seconds of safety slack. Slack is 0.1 H100-hour at admission. It is never a bill or optimizer credit. Immediate settlement permits the most favorable staggering. Parallel bookings, pauses, moving pins, retries and queue delays may tighten the schedule. Spare seconds show the residual at that modeled peak, subject to much larger practical timing uncertainty.

The last 262K opening needs 18,045 seconds with slack, after all 131K work. The stress test subtracts that hold, all four projected 131K bills at the indicated rate and the first three 262K fixed allowances. Any positive balance still has to cover at least the variable part of those three openings. This is a necessary condition only. In the separate mixed-rate fit we fix just D2 at 131K and solve for the other five or seven stages.

## Scope and authority

Every proposal uses fresh seed-42 training on 10B positions per student. P1/P2 isolate residual depth. Adding D2 compares two-transition designs while changing both dynamics and initialization. Dropping D1 loses one-step family, DDIM depth and interaction comparisons. Reduced rosters need separate prospective review.

The ceiling on the position-weighted harmonic mean over **all five widths** comes from 500 genuine optimizer H100-hours. A middle threshold above this ceiling can coexist with naturally slower work elsewhere. No deliberate slowdown, previous-round credit, diagnostics, pauses, replays or lost updates count. Screen, reserve, teacher, workload identity, gates, locks, real capacity and the four-week deadline still require independent review. The original 32-card cap includes queued commitments. Four QR7 transfer holds count once in the campaign. Their separate temporary capacity through January 3 at 01:16 UTC is exclusive to QR7. No other phase room funds this comparison.

## Reproduce from experiments/icml2027

```sh
python -BS -m unittest discover -s state_history/tests -v
python -BS -m state_history | cmp - state_history/TABLES.md
(cd boundary_snapshot/evidence && LC_ALL=C sha256sum *.json) | sha256sum
```

The public balances cover these closures and the four QR7 holds only. Any pending probes require separate reservations. The baseline includes the seven settled [prior diagnostic charges](../combined_account/__init__.py). The graph reference uses 100 synchronized generated 131K updates after 20 warmups. No new rate is inferred from arithmetic. Supply independently authenticated public paths and SHA-256 values for the [combined study](../combined_device/DESIGN.md).

```sh
python -BS -m state_history \
  --charges "$C" --charges-sha256 "$CP" \
  --arithmetic "$A" --arithmetic-sha256 "$AP" \
  --matches "$M" --matches-sha256 "$MP" \
  --timing "$T" --timing-sha256 "$TP"
```

For an arithmetic-only closure omit the timing pair and use the one-entry bill and arithmetic-only agreement. For a first bill without results use just the charges pair. For both closures replace those files with the cumulative bill and complete agreement. The [account verifier](../combined_account/README.md) charges even failed attempts. The [agreement verifier](../combined_effect/README.md) binds both summaries and checks all public trajectory comparisons. Only exact matched arithmetic and a complete usable timing with both successful in-limit closures can contribute a second sensitivity. Public pins cannot authenticate private worker records or a live allocation. The tests duplicate a public clock in memory solely to exercise a null comparison.
