# What a three-student round would retain

[Recomputed bounds](TABLES.md) · [Student recipes](../state_loop/README.md) · [Review requirements](../state_review/README.md)

[Using the new measured D2 rate](MEASURED.md)

The sensitivity uses the [complete replay clock](../graph_device/TABLES.md) at 131K only. Keep the original training pools and historical component snapshot for comparison. The [diagnosis charges](../graph_account/TABLES.md) update the campaign and diagnosis totals. The three-reader scenario would lose the matched DDIM depth control. Reproduce it with the following commands from the experiments directory.

```sh
rate_input=$(python -BS -c 'import json;x=json.load(open("graph_device/timing.json"))["summary"];assert x["matches_arithmetic"] and x["usable_for_feasibility"];print("%.10f"%x["rates"]["synchronized"]["positions_per_second"])')
python -BS -m state_three --d2-rate "$rate_input" |cmp - state_three/MEASURED.md
```

**Keep the proposal on hold.** Three students reduce the rate needed to fit the middle widths. They also have fewer useful positions from which to earn 500 H100-hours. At the illustrative costs and 57,000 positions/s for every 524K opening, even an optimistic calculation tops out at 492.778 credited hours. The old screen relaxation gives 526.743. The distinction matters before spending the first hour.

| Fresh seed-42 roster | Positions | Cards if concurrent | Comparisons |
|---|---:|---:|---|
| P1/P2 | 20B | 16 | One versus two residual transitions |
| P1/P2/D2 | 30B | 24 | Also compare residual and DDIM at two transitions |
| P1/P2/D1/D2 | 40B | 32 | Also measure the effect of adding a DDIM transition and its difference from adding a residual transition |

P2 versus D2 changes both the initial state and dynamics. It cannot separate Gaussian initialization from the DDIM update. Dropping D1 also loses the one-transition family comparison. Each proposal assumes a shared prefix condition, training-only teacher, matched order and fresh 10B positions per student. A single seed limits inference. Any reduced roster needs prospective review of the changed questions and release. This calculation changes no gate or authority.

## What is paid and what earns credit

The [public account](../graph_account/__init__.py) through the component study includes all four earlier diagnostic charges once. The [QR7 ledger](../qr7_account/TABLES.md) keeps four separate 2,870-minute transfer holds. The temporary 32-card allowance is exclusive to QR7 through January 3 at 01:16 UTC. The original 32-card cap includes queued commitments. No spare QR7 capacity, prior training, generated work, idle time, replays, validation, retries or lost updates earn new optimizer credit. Graph diagnostics would use the diagnosis and campaign budgets only. The calculation uses no extra funding from transfer, confirmation, evaluation or any other pool.

Eight H100s convert 450 worker seconds to one H100-hour. For n students the position-weighted harmonic mean across all synchronized optimizer steps, including teacher work, must be at most n × 10B / (500 × 450) positions/s. Deliberately slowing training would invalidate the efficiency comparison. A genuine shortfall calls for a revised scientific plan. Qualification, development gates, source and teacher checks, capacity, actual charges and the four-week deadline require separate verification.

## Ten bookings per student

Two uninterrupted intervals per width cover 120 opening updates and the balance. The five stage lengths are 8,834, 2,048, 512, 256 and 128 updates. The final 16K update has 16 × 15,936 positions. Screen covers 6,778,774,528 positions through 65K. The next three widths each contribute 2³⁰, with 131K and 262K sharing finalist room and 524K using reserve.

For each interval with P useful positions and optimizer rate r, expected billed seconds equal V/r + T. Ideal sets V = P and T = 0. The [historical model](../width_forecast/__init__.py) adds 5% or 15% variable work, two discarded updates on each [restart](../cycle_four/replay.py) and 2.2 update equivalents per opening for tracing. Setup, checkpoint, ordinary and full development allowances are respectively 3, 0.5, 1 and 5 minutes in the illustrative case and 5, 1, 2 and 10 in the higher case. Scale evaluation minutes by the assessed length divided by 131,072. Actual student bills remain unknown.

The [fixed stops](../cycle_four/campaign.py), [save rules](../training/train.py) and [additional assessments](../cycle_four/long_eval.py) give these minimum counts for a successful screen.

| Width | Saves | Ordinary | Full at this width | Extra full |
|---|---:|---:|---:|---|
| 16K | 73 | 65 | 6 | Canonical 16K |
| 65K | 20 | 16 | 2 | 131K |

Four startups and these checks give 89 or 174 fixed minutes per student. This omits incremental charges for the moving 24-hour pin and any additional attempts. The earlier [corridor](../state_corridor/README.md) allowed screen to use the entire phase after only percentage overhead.

## Booking and credit tests

The [historical policy](../../../scripts/icml2027-cycle-four-follow.py) fixes 150, 180, 300 and 510 minutes for openings from 65K onward. Use the smallest fitting 16K opening in the 15–2,880 minute range. A continuation must fit the larger of its expected bill and 20 + 1.05D minutes, bounded by 45 + 1.45D and 2,880 minutes. Round up to whole minutes. D is the projected optimizer time in minutes. For this test each width's profile and interval rates coincide.

The [backwards search](../state_mixed/__init__.py) minimizes prior charges plus the next hold and 45 seconds of slack over all valid orders. Waiting for each prior booking to close frees surplus holds. This gives the most optimistic budget test, with no wall-time guarantee. Three concurrent 262K openings alone need 120.1 hours against 112.6489. The last opening still requires 40.1 hours after every 131K stage finishes, even if previous openings release early. Only the ideal bill and last-opening inequalities survive arbitrary pauses without extra timing assumptions.

Fit columns report the first integer common rate clearing the specified bookings. The search first relaxes the continuation upper window. If a bill still exceeds that window, every faster rate faces the same or a smaller ceiling. Jump to the first rate that pays the bill within today's ceiling and recheck. This matters in the extreme higher-cost four-student sensitivity. A numerical minimum says nothing about attainability. The separate D2 table fixes only its 131K rate. The default comes from [100 earlier synchronized generated updates](../state_mixed/TABLES.md). No new integrated rate is assumed.

For screen and finalist separately, relax holds and give every eligible second the cheapest multiplier. With phase room B in worker seconds, credit cannot exceed (B − n ΣT) / (450 min(V/P)). The remainder of 500 must come from 524K. For opening rate q equal to the 100-step profile, let H be the preferred rounded tail booking in seconds, capped at 48 hours. The last eight steps can run at another rate. Their credit per student is at most max(0, H − T) × P/V / 450. Add 120 × 16 × 524,288 / (450q) for the opening. The total decreases with q, giving the largest possible integer value for the slowest profile. Faster warmup or extra paid costs can tighten it. Slower warmup requires a calculation using observed opening seconds.

The 57K sensitivity lies within the [previous readers' range](../width_activity/TABLES.md). New teacher-supervised rates remain unknown. At that opening speed, keeping all other illustrative assumptions would require average fixed screen overhead of at most 70.038 minutes per student. The 10% margin column requires 1.10 times the projected opening cost to fit. Higher costs rule out all three roster sizes under these assumptions. Hours and minutes in the tables are rounded for display. Actual rates, charges and control coverage decide whether another review is warranted.

## Reproduction

From `experiments/icml2027` run

```sh
ulimit -v 130000
python -BS -m unittest discover -s state_three/tests -v
python -BS -m state_three | cmp - state_three/TABLES.md
python -BS -m state_three --d2-rate 120000.25
```

The final command uses an illustrative caller-supplied decimal. In Python, `middle(3, "illustrative", d2=rate)` accepts a positive integer or Fraction. A missing bound means the associated test fails for every finite common rate. Tests enumerate all 125 labeled three-student progress states around each reported threshold and cross-check existing two- and four-student calculations. No training records or scheduler calls are required.
