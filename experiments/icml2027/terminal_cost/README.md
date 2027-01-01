# Comparing one and two reads at a common training budget

## Primary comparison at 10 billion positions

At [step 11,778](TABLES.md), F2 used 215.879 retained optimizer H100-hours and F1 used 212.802. At the lower budget, F2 saved **0.4193%** of F1’s ordinary 16K loss [0.2289%, 0.6026%]. The corresponding unadjusted difference was 0.4082% [0.2313%, 0.5848%]. The sign is encouraging. Neither point estimate reaches the 0.5% target, and both intervals include that target.

The common clock interpolates F2 between steps 11,650 and 11,770, with weight 0.985504 on the latter. The early bracket includes zero. Loss saved was 0.015476 nats per target at 16K and 0.015467 at 4K. The difference of 0.000009 [−0.001760, +0.001761] offers little evidence that the second query uses the extra 12K. H2 trails H1 by 2.1813% [1.8390%, 2.5525%] on the same basis. These paired intervals condition on one training seed and the measured clocks.

## Interim measurement after 262K training

The [step 11,650 comparison](TABLES.md) puts F2 ahead of F1 by 0.3879% at equal positions and by 0.3406% [+0.1581%, +0.5211%] at equal retained optimizer time. The point estimate falls short of the 0.5% target and the interval spans that target. Using the earlier saved F2 checkpoint alone gives +0.0204% [−0.2387%, +0.2640%]. The interpolated value depends on the shape between checkpoints.

H2 trails H1 by 2.294% on the same interpolated clock. Both comparisons use 16K language loss. The [separate constructed results](../window_gain/SUMMARY.md) test prediction at the full trained width. The primary comparison remains fixed at step 11,778.

The [design](DESIGN.md) fixes the checkpoint grids, two clocks and estimands before any of these stages close. [Replay](run.py) reconstructs each four-reader development comparison on the corresponding grid and checks the [training log](clocks.py) through its last step. A missing save, a changed interval or a missing member of a pair blocks the calculation. A later stage can finish independently of an earlier report.

## First stage endpoint at 131K

F1 reached step 11,394 in 132.87 retained optimizer hours. F2 needed 1.36% more time. Interpolating F2 to F1's time yields [0.3594% lower ordinary 16K loss](TABLES.md) [0.1709%, 0.5397%]. Its estimated additional advantage for extending the scoring input from 4K to 16K was 0.00101 nats [−0.00106, 0.00288]. H2 had 2.285% higher loss than H1 at their common time.

These estimates preceded the main comparison at step 11,778. The [separate comparison](../wide_clock/README.md) fixes an earlier two-read checkpoint and interpolates the one-read control. Here we fix the cheaper stage endpoint and interpolate the more expensive reader. The two estimates address different budgets.

For a completed stage, use the restricted training mount with the published [ordinary](../wide_language) and [boundary](../boundary_snapshot) receipts. Run from `experiments/icml2027`. Set `ROUND` to the private round-four root and `REVIEW` to your private output directory. The evaluator reads the archived update records, sidecars and development reports. It does not run a model or open the confirmation and test panels.

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -B -m pytest -q --import-mode=importlib -p no:cacheprovider terminal_cost/tests terminal_effect/tests
python -B -m terminal_cost.run --root "$ROUND" --step 11394 > "$REVIEW/interim-131.json"
```

Use steps 11,650 and 11,778 for the other two completed grids. Check two independent reconstructions before archiving any results.

## Reading the estimates

[Paired resampling](../terminal_effect/__init__.py) uses the same parent draws across both families and windows. The `same` field is the observed endpoint comparison at equal training exposure. Each clock fixes the cheaper endpoint and brackets the other trajectory at that cost. The `before` and `after` fields are observed comparisons. The `interpolated` field estimates the comparison at equal cost. It is absent without overlap. Positive gains favor two reads. The relative effect divides the paired difference by the one-read mean in each bootstrap draw.

Only synchronized optimizer seconds from the retained training prefix count toward `credited_hours`. Eight H100s contribute to each update. The recorded cumulative `trainer_hours` can also include overhead and work lost at an interruption. We never add superseded log rows. Neither clock represents inference or total cluster billing.

A model can improve ordinary language and still fail at long-range use. These 4K and 16K measurements cannot by themselves qualify any model. Treat uncertainty in interpolated effects separately from their paired sampling intervals, especially on the sparse final grid.

## Checking the public summaries

Place only the completed JSON receipts in a single directory with names such as `step-11394.json`. Keep the reviewer's mapping from each filename to its SHA-256 separate. Call `terminal_cost.table.report(pins, directory)` to verify the chronological prefix or `terminal_cost.table.render(pins, directory)` for the checked Markdown report. The [renderer](table.py) reconstructs the means and interpolation from published effects. Independent private replay is still needed to authenticate optimizer timing and the correlations between checkpoints used by the bootstrap.
