# Can one trainer-hour target reach all six final stages?

Use this read-only sensitivity check before registering the three pairs of 200M runs at seeds 42, 43 and 44. It reports which projected trainer-hour targets meet the timing conditions for [transfer review](../transfer_training/confirmation.py). It selects no target, changes no registrations and reads no checkpoints, model outputs or scheduler state. Every output is a projection. Actual eligibility still requires independent replay of all six training histories.

## Inputs

Call `confirmation_window.project(clocks, bands=[0, 0.5, 1], tolerance=0.02, target=None)` or pipe the same arguments as a JSON object to the CLI. Use the prospectively specified bands and tolerance. The values in this generated example are illustrative.

```bash
cd experiments/icml2027
python -B -S - <<'PY' | python -B -S -m confirmation_window
import json
def arm(offset):
    decisions = [150 + offset]
    for i in range(1, 129):
        extra_seconds = {1: 220, 2: 120, 121: 450}.get(i, 0)
        decisions.append(decisions[-1] + (90 + extra_seconds) / 450)
    return dict(decisions=decisions, records=[t + 60/450 for t in decisions[1:]])
clocks = {
    str(seed): dict(candidate=arm(i/10), control=arm(i/10 + 0.3))
    for i, seed in enumerate((42, 43, 44))
}
print(json.dumps(dict(clocks=clocks, bands=[0, 0.5, 1], tolerance=0.02, target=160)))
PY
python -B -S -m unittest discover -s confirmation_window/tests
```

Each arm supplies two lists in cumulative **trainer H100-hours**. On eight cards, 450 elapsed trainer seconds cost one H100-hour.

* `decisions` has 129 strictly increasing times. Entry zero is step 11,650, the final 262,144 update. Entries 1 through 128 are steps 11,651 through 11,778 at 524,288 positions per row. Project each time after the update and before that step's development, on a trajectory where the proposed target has not yet triggered. Include the clock carried from earlier widths and all earlier charged development, checkpoint writes, replay and launch or restart costs on that clock.
* `records` has 128 times. Entry `i-1` is the projected recorded time **if** update `i` within the final stage first reaches the target. It includes the development and retrieval evaluation forced by that pin, through the time sampled by the [record writer](../staged_training/worker.py). It precedes that checkpoint's write. A record must equal or exceed its decision time. It can exceed a later hypothetical decision because the later path did not incur this additional pin.
* Price the 262K boundary checks after decision zero, including the repeated 131K check when advancing. Include setup for the 524K stage, instrumented replay on the second update, qualification at update 120, the subsequent restart and all ordinary validations as applicable. Count any overlapping development once. The separately launched 131K observer costs scheduler hours outside this clock. Historical teacher preparation is charged once upstream. Teacher inference during training remains in the update time.

## Interpretation

The [trainer](../confirmation_training/worker.py) uses the [first pre-development decision](../long_training/worker.py) at or above the target. Every arm must have a decision strictly below the target at step 11,650 and one at or above it by step 11,778. This yields the open lower and closed upper bounds `final_stage_after` and `final_stage_through`. A long boundary evaluation can consume the remaining overshoot allowance before the first 524K update.

The six crossing steps stay fixed between consecutive decision times, including the right endpoint. The [pair matcher](../evaluation/decision.py) assigns a step's within-stage fraction `i/128` to the band on the right of an interior edge and puts 1 in the last band. Candidate and control must share a band within each seed. For recorded times a and b, the pair gap `abs(a-b)/min(a,b)` must be at most `tolerance + 1e-12`. The [overshoot check](../confirmation/contract.py) requires `max(a,b)/target - 1 <= tolerance` without additional slack. We also check the [transfer bound](../transfer_readiness/evidence.py) on each recorded time. Tolerance lies in [0, 0.02].

* `timing_windows` lists the closed intervals of positive binary64 targets passing these tests. Inside each constant-step interval, only overshoot varies. The diagnostic tests the right endpoint and uses an ordered bit search for the first passing float. It merges adjacent passing ranges. The exact comparison matters because `102 / 100 - 1` exceeds `0.02` in binary64.
* `necessary_windows` keeps ranges passing two additional necessary conditions. The [registration budget](../phase_d_parent/roster.py) requires six times the target to fit 2,400 H100-hours. Even at a smaller target, the six projected crossing receipts together can exceed the phase limit.
* `target` gives diagnostics for one optional fixed target. Exit 0 means the supplied target passes the necessary checks, or at least one necessary window exists if no target was supplied. Exit 1 means the requested check failed. Exit 2 means invalid input.

These conditions cannot establish scheduler affordability. The receipt sum excludes work after each crossing, final saves, other phase charges and any separate costs. Independently review the registered parent durations, later reserve, actual scheduler charges, 32-card commitments and calendar. The [cohort dispatcher](../confirmation_ops/cohort.py) requires 20 to 2,880 minutes per parent role even though the proposal accepts 15 to 2,880. The check assumes the given paths and successful stage gates. New pin costs can affect later training. Replay, model identities, parameter matching, full 10B completion, accuracy and serving remain separate requirements. Re-run with plausible rate and overhead variations to assess sensitivity before freezing any target.

## Sensitivity using the 34-screen snapshot

The 34-screen snapshot placed S28 and S30 in the repeated-state group and S27 and S35 in the single-pass group. Selection still requires all 38 records, the 2,048-step continuations and a matched-cost decision. For one sensitivity check, reuse each model’s measured 16K positions per second for all five lengths and all three seeds, with zero extra time for warmup, validation, saves, startup, recovery and scheduling. Use two illustrative exposure bands split at half the stage. The [constant-rate calculation](profiles.py) verifies each input report. Use the [scenario output](../../../results/icml2027/qualification/common-clock-34.json) to check the arithmetic, then replace the assumptions with stage-specific estimates before any registration.

The 524K stage starts after 8,926,258,176 positions and ends at 10 billion. For a usable target, even the slowest arm must have entered that stage before the fastest has finished. At constant rates this requires a speed ratio strictly below 1.1203. More constraints apply to the exact update and the receipt.

| Hypothetical pair | Speed ratio | Target must exceed | Target at most | Any window passes the scenario |
|---|---:|---:|---:|---|
| S28 and S27 | 1.021 | 48.45 | 53.18 | Yes |
| S28 and S35 | 3.156 | 152.91 | 54.28 | No |
| S30 and S27 | 1.169 | 55.50 | 53.18 | No |
| S30 and S35 | 2.755 | 152.91 | 62.18 | No |

The bounds are trainer H100-hours. They describe overlapping stage exposure before the stricter timing tests. These calculations cannot predict rates at 524K or authorize an experiment. A model can win at 16K and still lack a credible 524K comparison. S35 also has a separate [structural reach limit](../window_review/README.md). Preserve the winner under the fixed rule even when a later stage is infeasible. Do not choose an easier opponent or add artificial delays to fit a window.

```sh
export PYTHONPATH="$PWD/experiments/icml2027"
python -B -S -m confirmation_window.profiles | cmp - results/icml2027/qualification/common-clock-34.json
python -B -S -m unittest discover -s "$PYTHONPATH/confirmation_window/tests" -q
```
