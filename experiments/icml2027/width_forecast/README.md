# Can four readers finish the long stages after 131K qualification?

**The answer depends on the measured 131K rates and closed charges.** In the public 65K reference, constant matrix throughput projects 61,336 positions/s per eight-card worker. Constant time per segment visit projects 49,914. With the illustrative overhead below, the 131K tail and 262K stage need a common rate of **54,721** while the entire 131K qualification reservation remains unavailable. The two projections fall on opposite sides. Neither measures the new width.

This is a conditional diagnostic at step 11,002. It has no live account, launch or gate authority. The [earlier phase estimate](../phase_cost/README.md) begins before 131K. Here the first 120 updates at that width have already been deducted from remaining exposure. Later observations cannot turn this historical comparison into a current balance.

## Reproduce and refresh

Run from `experiments/icml2027` with the standard library.

```sh
python -BS -m unittest discover -s width_forecast/tests -v
python -BS -m width_forecast --reference
python -BS -m width_forecast
```

The reference reads just the four pinned step-8,954 interval records as rate anchors. The default also checks the public [checkpoint chains](../boundary_snapshot/README.md) through 10,882 and 11,002 with their checkpoint, sidecar, replay, seed and clock links. It reports missing readers, lists partial observations separately and uses one common source width for all four rates. A reported hold at 10,882 suppresses four-reader scenarios. A broken chain fails. Once all four 11,002 records are available, each reader's 120-update interval replaces its 65K estimate. The host uses [100 post-warmup updates](../training/qualification.py) for actual reservations. The interval includes warmup and is only a proxy for that value.

After independent reconciliation of **all** 131K qualification attempts across the four readers, including retries, the following form replaces the 96-hour assumption with their aggregate H100-hour charge.

```sh
python -BS -m width_forecast --qualification-paid-hours "$CLOSED_131K_HOURS"
```

This option requires four complete chains. Supply the incremental qualification charge only. Omit the earlier 47.74, any released reservations and all subsequent work. The tool checks consistency with saved optimizer time but cannot authenticate an invoice. Open allocations, mixed closures, other commitments, pauses and additional attempts require a fresh ledger review.

## Budget and runtime

The [pre-131K ledger](../restart_audit/reservation.json) records 47.74 of 500 finalist H100-hours spent and zero of 700 reserve. Four three-hour qualifications on eight cards each hold up to 96 H100-hours on a single attempt. This leaves 356.26 for the finalist phase. Each future wave checks room for the whole reservation. At hypothetical closure only its estimated charge is deducted. The reserve belongs to 524K. An unused balance cannot fund the earlier phase.

The model assumes four synchronized eight-card workers, no additional commitments, and all other phases within their own caps, whose sum is the 7,500-hour program limit. The [host](../../../scripts/icml2027-cycle-four-follow.py) requires available room in both the phase and the program, leaves 0.1 H100-hour slack, rounds the allowed minutes down and caps each request at 2,880 minutes. A tail must fit 1.05 times the slowest projected optimizer duration plus 20 minutes. The requested minutes are the smaller of that spending limit and the ceiling of 1.45 times that duration plus 45 minutes. Profiles instead have fixed reservations. The program counts queued and restarting commitments against the 32-card cap.

The table uses the illustrative matrix scenario. Rates are positions/s per eight-card worker. The phase column holds the peer width's projected bill fixed and solves for the minimum harmonic mean worker rate across both allocations of a width when both remain. The time column holds the candidate reservation fixed and gives the minimum rate **for each worker**. Changing a rate can change the next reservation.

| Interval ending | Updates | Positions per reader | Phase minimum rate | Minutes | Time minimum rate |
|---:|---:|---:|---:|---:|---:|
| 11,002 | 120 | 251,658,240 | already allowed | 180 | 26,691 |
| 11,394 | 392 | 822,083,584 | 47,857 | 375 | 40,101 |
| 11,514 | 120 | 503,316,480 | 50,617 | 300 | 31,880 |
| 11,650 | 136 | 570,425,344 | 50,617 | 254 | 43,914 |
| 11,770 | 120 | 1,006,632,960 | 15,601 | 510 | 37,494 |
| 11,778 | 8 | 67,108,864 | 15,601 | 72 | 33,046 |

The 262K qualification needs 160 H100-hours available together. The 131K tail alone must sustain at least 40,918 positions/s under these assumptions to leave that room plus slack. The 524K qualification needs 272 hours available together. A generous phase budget can still miss its per-worker deadline. The illustrative projection takes 16.51 hours of sequential waves with concurrent readers and requires 18.70 hours before the [calendar cutoff](../iterative/campaign.py) of January 26, 2027 at 00:00 UTC to fit their request windows. These figures omit queue and review delays. The worker rechecks the calendar on entry.

## Sensitivity at the original 65K reference

The [width calculation](../width_work/README.md) models the extra group replay above 65K. For each reader the reference rate scales by the ratio of anchor to target matrix work per position. The alternative scales with segment visits per position instead. It uses 64 visits per 65K rank update and 188 per 131K update, with twice the positions. This alternative is shown only before measured 131K intervals are complete. Both are arithmetic hypotheses.

| Assumption | Common finalist rate needed | Finalist hours left | Reserve hours left | Maximum qualification bill for finalist total |
|---|---:|---:|---:|---:|
| Optimizer only | 47,302 | 81.52 | 544.40 | 177.52 |
| Add restart and trace | 48,055 | 77.14 | 536.86 | 173.14 |
| Add setup, saves and validation | 52,154 | 49.14 | 508.86 | 145.14 |
| Illustrative, add 5% other costs | 54,721 | 35.40 | 501.08 | 131.40 |
| Illustrative, 25% longer per later doubling | 54,721 | −6.39 | 404.93 | 89.61 |
| Illustrative, constant segment time | 54,721 | −31.61 | 461.96 | 64.39 |
| Higher overhead | 65,090 | −18.47 | 458.58 | 77.53 |

The last column solves only the shared phase inequality. It is independent of the initial reservation. For example, in the slower-doubling case a reconciled 131K qualification charge below 89.61 would clear that arithmetic constraint. A fresh calculation must still check every wave's runtime and reservation. Results downstream of a conflict describe hypothetical continuation only.

* Each allocation adds two discarded [restart trials](../cycle_four/replay.py). Each new width adds one traced duplicate priced at 2.2 ordinary updates, rounded above the [65K trace ratios](../stream_accounting/cycle-four.json). The clean repeat belongs to the credited trajectory. The optimizer-only scenario omits these mandatory costs as a lower bound.
* The illustrative setup takes three minutes per allocation and each save takes 30 seconds. Text checks take one minute and full evaluations take five minutes at 131K, scaled linearly with evaluation width. The [training loop](../training/train.py) schedules four text checks in the 131K tail, two in the 262K tail and one in the 524K tail. Each allocation ends with full evaluation. A passing 262K boundary adds [one more 131K evaluation](../cycle_four/long_eval.py). The JSON lists save and evaluation steps. Higher overhead assumes five minutes for setup, one per save, two per text check and ten per full evaluation.
* Add 5% of saved optimizer time for other work in the illustrative case and 15% for higher overhead. These hypothetical residual costs exclude explicitly priced trials, validation, setup and saves. The slower case multiplies time per position by 1.25 at 262K and 1.5625 at 524K. No scenario infers billed hours from trainer time.

The [round floor](../cycle_four/README.md) separately requires 500 eligible optimizer H100-hours. The illustrative forecast adds 430.35 saved hours, requiring at least 69.65 earlier eligible hours if all future updates qualify. The [recovery review](../restart_audit/README.md) credited 132.2453 hours at admission. With all four chains, the calculation subtracts 98.5611 interrupted hours exactly once from the cumulative saved clock to bound possible credit. The discarded suffix already lies outside the trajectory. Only an independent closure review can establish eligibility. Every width still needs its hardware, development, charge and calendar checks.
