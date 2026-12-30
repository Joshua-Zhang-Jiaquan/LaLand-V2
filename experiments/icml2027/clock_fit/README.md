# Price a hypothetical continuation from public timings

From `experiments/icml2027`, supply two to four different completed screen numbers. The example uses existing public reports and a pinned [timing panel](../../../results/icml2027/qualification/clocks-dec30-24.json). Those numbers illustrate the command only.

```sh
python -B -S -m clock_fit --reports ../../results/icml2027/screens --runs 27 28 30 \
  --anchors ../../results/icml2027/qualification/clocks-dec30-24.json \
  --sha256 23a4d01a9f3eafcd9ed7f870104f873584cc33da5b15fbf85931a442763e153c
python -B -S -m unittest discover -s clock_fit/tests
```

This is a timing projection. The tool reads public development aggregates, ignores evaluation scores and scheduler bills, and writes JSON to stdout. It cannot qualify, rank, schedule or pause a run. Exit 0 means a projected search interval exists. Exit 1 reports an empty interval with a null target. Invalid inputs exit 2.

## Cost and timing

* Start at each actual trainer exit at update 512 plus separately verified teacher preparation for S23 and S24. Student forward work is already in the measured time. One H100-hour equals 450 elapsed seconds on eight cards. The reported additional hours through update 2,048 exclude previous work and the final checkpoint write. They do not include a scheduler reservation.
* When available, the nominal estimate uses each arm's published ordinary update, validation, save and final validation components after binding the panel digest, report digest, checkpoint and clocks. An arm missing from the panel uses its 512-update **trainer exit divided by 512** as a uniform cost. This spreads all prior overhead across new updates. Omitting both panel arguments applies that approximation everywhere.
* The two pure functions in [the arithmetic module](_rule.py) mirror the [registered calculation](../nomination/clock.py) so the CLI needs only the standard library. A test compares the function syntax trees and all constants. If C is the cheapest projected cumulative endpoint, the nominal search runs from the greater of 0.72 C and the latest priced exit plus 0.10 through 0.86 C. The registered grid preference and tie rules yield a single provisional T.
* All scenarios keep that T. Compare the uniform exit cost, training time alone across all 512 updates, the 100-update profile alone, 10% reductions and increases in future component costs, and 30 additional seconds at restart. Each scenario's `search` gives the implied cost bounds for context. No alternative T is selected. These assumptions have no assigned probabilities.

## Read the crossing risk

`window_from_exit_seconds` uses trainer time since the screen exit. Queue delays are outside this clock. `grid` is the first projected regular publication at or beyond T on an uninterrupted path. Negative `slack_seconds` means that price exceeds 1.02 T. `off_grid_pause` lists the first and last updates where an independently sampled clean pause could still land in the window before that grid crossing. Each is an alternative. It assumes the pause takes effect at that exact update. Validation or a save can shift later updates by more than the available slack.

The [nomination review](../nomination/README.md) reconstructs the actual 512 clock components and selects the real roster and threshold. Use [live observation](../crossing_review/README.md) only after authorization. The [post-exit audit](../finalist_dev/clocks.py) tests the first actual publication at or above T, including pauses, against the 2% limit. A later checkpoint cannot repair a missed crossing.
