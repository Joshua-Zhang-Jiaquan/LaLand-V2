# How fast must one eight-card worker be?

[Fixed scenarios](../../../results/icml2027/qualification/calendar.json) · [Accounting code](timeline.py) · [Tests](tests/test_timeline.py) · [Earlier rate projection](../transfer_readiness/README.md)

At the historical throughput estimate, **the 1B pair exceeds its 1,600 H100-hour budget even if all packed computation is free**. Its four long stages alone need about 1,832 H100-hours at a flat 13,028 positions/s. This is a planning result. We have no measured 1B rate, approved models or live availability in this calculation.

The first useful hardware measurement after the required gates is each arm's 16K streamed profile. The [registration check](../transfer_training/registration.py) caps every wider assumed rate at that arm's measured streamed rate. Increasing only the packed rate cannot rescue a rate as low as this estimate. Two eight-card nodes can run both arms at once. More nodes cannot shorten either serial training history under this protocol.

## Time and budget under slower long rows

The 200M scenario starts from historical 16K rates of 417,530 packed and 78,270 streamed positions/s per eight-card node. The [earlier matrix-work ratio](../costing/budget.py) divides both by 464.11/77.25 for the illustrative 1B scenario. Retention `r` means a streamed rate of `S × r^d` at each longer width, where the number of doublings `d` is 2, 3, 4 or 5 from 16K. Thus 90% retention gives 81% at 65K and about 59% at 524K. All arms are equally fast in this calculation.

| Phase | Retained per doubling | H100-hours | Wall hours with 2 free nodes | Wall hours with 4 free nodes | Phase budget | Window |
|---|---:|---:|---:|---:|---:|---:|
| 6 × 200M | 100% | 1,328 | 83.0 | 55.3 | 2,400 | 144 h |
| 6 × 200M | 90% | 1,799 | 112.4 | 74.9 | 2,400 | 144 h |
| 6 × 200M | 75% | 3,226 | 201.6 | 134.4 | 2,400 | 144 h |
| 2 × 1B | 100% | 2,685 | 169.4 | 169.4 | 1,600 | 120 h |
| 2 × 1B | 90% | 3,628 | 228.4 | 228.4 | 1,600 | 120 h |
| 2 × 1B | 75% | 6,486 | 407.0 | 407.0 | 1,600 | 120 h |

The table uses whole runs in waves on a fixed set of free nodes. Four nodes split six arms into waves of four and two. The machine-readable report also includes a lower bound allowing fractional scheduling. With 25 or more of the 32 cards committed elsewhere there is no free eight-card node. An available node count is an input assumption, never a live inventory.

## Minimum 16K streamed rate

Each cell below gives positions/s per node, rounded up, under the same assumptions and whole-run schedule. We solved both the budget and calendar inequalities for the common 16K streamed rate at the fixed packed rate. Each constraint has the form `a + b/S ≤ limit`. The code also checks the physical update count including replays when the reserve is small. A blank rate in the JSON means the packed work alone exhausts the budget or there is no worker for the timeline.

| Phase | Retained per doubling | 1 free node | 2 free nodes | 3 or 4 free nodes |
|---|---:|---:|---:|---:|
| 6 × 200M | 100% | 92,523 | 42,226 | 40,396 |
| 6 × 200M | 90% | 130,614 | 59,610 | 57,027 |
| 6 × 200M | 75% | 246,112 | 112,322 | 107,454 |
| 2 × 1B | 100% | 51,405 | 24,565 | 24,565 |
| 2 × 1B | 90% | 72,369 | 34,583 | 34,583 |
| 2 × 1B | 75% | 135,937 | 64,960 | 64,960 |

Even under the flat scenario, 24,565 positions/s leaves only **0.031 H100-hours** between the 1B forecast and its ceiling. A measured 16K number just above this floor does not justify advancing. Actual calibration charges, stage rates, prior debits, queues, timeouts, failures, development work, archival space, memory safety and matched exposure all matter.

## What the clocks include

* The [training plan](../../../PLAN.md) uses exactly 10B fresh positions per arm. Of these, 4,631,035,904 are packed at 16K. The final adjustment is one streamed update of 254,976 positions. Another 5,368,709,120 positions are streamed across 65K, 131K, 262K and 524K. The clock uses the streamed rate for the adjustment, consistent with [transfer registration](../transfer_readiness/cost.py).
* The 1B schedule first runs [four calibration jobs](../transfer_qualify/README.md) in sequence. Each path has 120 synthetic updates plus one replay, or 63,438,848 physical positions. We estimate a combined charge of 25.70 H100-hours at the historical rates, or 3.21 serial wall hours. We vary streamed calibration speed together with production in the threshold calculation. The real registration consumes actual charges.
* Each arm has five 120-update profiles and five continuations. The profiles contribute to the 10B. Repeating update two at each width adds 16,252,928 physical positions per arm. The [separate 131K observer](../long_dev131/README.md) follows the 65K endpoint. There is also an inline check at the 262K boundary. Including the separate observer and excluding retries or pauses, confirmation needs at least 66 jobs and transfer at least 26. Prior hardware qualification has a separate charge.
* The production estimate divides fresh-update time by 0.8. This reserves 20% of planned time for replays, setup, saves and other charges including the observer. With calibration the 1B forecast is 2,685.43 H100-hours. Counting only physical updates and replays at the same rates yields 2,158.88 H100-hours. The reserve and the replay cost must never be charged twice. Neither scenario includes queue or review delays.
* [Operations](../transfer_ops/README.md) hold the full active timeout and settle completed jobs by actual usage. The segment estimates use whole-minute timeouts from 20 minutes through 48 hours with a 5–30 minute stop margin. At 13,028 positions/s the 1B 65K continuation alone takes 43.1 hours, or 53.9 if all of the reserve is consumed proportionally. A null timeout means a single interval cannot cover that estimate. A pause requires new inspection and admission. Timeouts are not extra charges.

## A budget can fit while the matched comparison fails

The first target crossing must land in a comparable band **during 524K**. At the assumed packed rate and 25,000 streamed positions/s, the pair costs 1,578.64 H100-hours in the forecast. Per arm, the raw update clock at the end of 262K is 529.88 H100-hours and the final clock is 625.32. A target common to those projections must exceed the first and be no greater than the second. If overhead raises time to reach 524K by 20%, the earlier endpoint becomes 635.85 hours. Then no single target works for both the original forecast and that slower clock.

This sensitivity check is necessary only. The [actual verifier](../transfer_training/receipts.py) checks the registered target, both arms' first crossings, discrete exposure bands, clock tolerances, parent lineage and evidence. No target is selected here. Wait for real profiles and a robust overlap before reserving either run.

## Reproduce

The calculator uses the Python standard library and the existing budget constants. It cannot schedule anything. From the repository root run

```bash
export PYTHONPATH="$PWD/experiments/icml2027"
python -m calendar_review check
python -m unittest discover -s experiments/icml2027/calendar_review/tests
python -m calendar_review scenario 1b --packed 69497 --stream 25000 \
  --retention 0.9 --reserve 0.20 --other-cards 16
```

The checks compare the independent stage, calibration and phase constants, the [earlier projection](../../../results/icml2027/qualification/transfer-projection.json), alignment, replay counts, cap, timeouts, rate floors and exposure sensitivity. They use no data or private approvals.

## Above 65,536 positions

The first stream profile stops before the default outer checkpoint activates. [Long-stage sensitivity](OUTER.md) and its [reproducible scenarios](../../../results/icml2027/qualification/outer-rates.json) show how an additional 10%, 25% or 50% in time per position changes the 1B pair's minimum rate.
