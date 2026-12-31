# Cycle four long allocation audit

Use `attest` on a closed, quiescent, authorized snapshot. The function reads metadata in the resolved per-reader results directory. It uses the Python standard library, writes nothing, and returns a JSON-compatible dictionary with no case records. The caller must independently authenticate the submitted ticket against its manifest and retain the identity of that allocation. The function assumes the frozen worker, seed 42 and the reviewed recovery project. No scheduler or training package is imported.

```python
from runpy import run_path

attest = run_path(str(host / "experiments/icml2027/width_checks/__init__.py"))["attest"]
record = attest(out, "F1", 10882, 11002, ticket)
```

Use two calls per width, each with its own signed ticket and matching snapshot. Only adjacent stops in the table are supported. A pause, partial interval, mixed attempt, changed cursor or missing evidence raises `ValueError`. A valid held endpoint reports `status="held at development gate"`. A complete hardware profile has `kind="profile"`. A completed or held stage boundary has `kind="stage_end"`. No return value clears a scientific gate or authorizes another allocation.

| Width | Previous end | Trace update | Profile stop | Stage end | Remaining updates |
|---:|---:|---:|---:|---:|---:|
| 131,072 | 10,882 | 10,884 | 11,002 | 11,394 | 392 |
| 262,144 | 11,394 | 11,396 | 11,514 | 11,650 | 136 |
| 524,288 | 11,650 | 11,652 | 11,770 | 11,778 | 8 |

## Evidence and limits

* `arm`, `start`, `stop`, `width`, `positions` and `cumulative_positions` describe one reader. Positions use 16 rows per credited update. The checker follows the [training curriculum](../cycle_four/campaign.py), opening cursor, prior profile, checkpoint sidecars and ordered release commitments. The 11,002 ticket binds the **65K** profile. Both 524K stops include all packet commitments, so the full training inventory root is recomputed there. Earlier stops expose a prefix only.
* `restart` checks the [two discarded probes](../cycle_four/replay.py) against the old cursor and the next two credited steps. `trace` checks the separate instrumented repetition of the second update of the width, even on the later tail. Both expose rank-update counts, 11,523 sample values per rank-update, equality counts and maximum differences for sampled parameters, Adam state and the six scalar diagnostics. Exact equality refers only to the recorded diagnostics. Rank checks here are ordered lists without per-rank IDs.
* Treat `drift_alarm=true` as a request for independent review. It flags any replay difference above the worker's absolute tolerance of 0.00001. The summaries lack component magnitudes for reconstructing the relative tensor criterion. An impossible scalar difference even allowing the worker's 0.002 relative tolerance fails validation. A quiet alarm gives no guarantee about subsequent numerical drift.
* `scalar_bound_sufficient` checks whether each reported absolute difference is at most the larger of 0.00001 and 0.002 times the absolute logged scalar. This condition suffices for either sign of the difference because the actual larger endpoint is at least as large as the logged one. `max_fraction_of_logged_scalar_tolerance` reports the maximum ratio across the comparisons. `sample_absolute_bound_sufficient` covers tensor samples separately. A false value leaves that bound inconclusive. The original worker compares both actual tensors.
* `profile` reaggregates [100 measured updates after 20 warmups](../training/qualification.py). The profile must stay below 96.8% peak board usage and every training update below 99%. Missing utilization samples produce a null mean. `trace` separately rebuilds the [operator, phase and rank accounting](../training/execution.py), including eight worker identities, allocation peaks, mass coverage, the opening matrix-work rate estimate and the execution-file digest. Two rows per rank each have one mass sample per 4,096 positions, with two initial empty backgrounds per row and 256 mass coordinates per remaining block. Matrix work is a logical estimate. Full-device utilization and sustained hardware FLOPs cannot be inferred from it.
* `allocation` covers only the current updates. `clock` derives `trainer_h100h` from adjacent clean exits and `credited_update_h100h` from synchronized update seconds times eight divided by 3,600. `other_trainer_h100h` is the difference. It includes restart work, evaluation and I/O. `instrumented_h100h` is a subset of that difference and is zero on the tail. The profile and trace describe the same opening window across attempts. Never sum them twice. Reconcile actual billing, phase limits and the campaign floor separately.
* `receipt` binds the ticket, checkpoint metadata, current-width rows and aggregates, including the clock, restart and execution commitments. This is an integrity summary for trusted snapshots. The caller must still verify the [payload and original hardware profile](../training/audit.py), scheduler closure and [development gates](../cycle_four_audit/README.md). The checker requires a nonempty current checkpoint and reads no weights, examples or evaluation packets.

## Synthetic tests

From `experiments/icml2027` run the following command. The fixtures replace only the training inventory root with a synthetic one. They cover all six transitions and include inconsistent receipts with refreshed execution hashes.

```sh
python -BS -m unittest discover -s width_checks/tests -v
```

## Replay on the previous width

[Step 8,954](profile-8954.json) tests the shared audit components against the actual first 120 updates at 65,536 positions on each of the four readers. Each earlier log is cut at its original endpoint and exit, outside the training folder. The test reconciles the checkpoint metadata with the existing receipt, the second update's hardware trace, the 20 warmup and 100 timed updates, and the training clocks. It leaves the current scheduler and the new widths untouched.

| Reader | Restart rank checks | Instrumented rank checks | Maximum sampled difference | Largest fraction of scalar tolerance |
|---|---:|---:|---:|---:|
| F1 | 16 | 8 | 8.89 × 10⁻⁶ | 0.271 |
| F2 | 16 | 8 | 3.28 × 10⁻⁶ | 0.677 |
| H1 | 16 | 8 | 1.87 × 10⁻⁹ | 0 |
| H2 | 16 | 8 | 1.33 × 10⁻¹⁰ | 0 |

F1 and F2 each triggered a scalar alarm at the absolute threshold. All 96 rank checks satisfy the sufficient bounds once the logged scalar magnitudes are included. All sampled tensor differences are below the absolute threshold. These observations describe the original 65K qualification, separate from the later recovery from step 9,728. This historical replay uses metadata and logged receipts. Later live decisions require additional binary checks, signed allocation review, fresh measurements and development gates.

Run `python -BS -m width_checks.prior --root "$ROUND" | cmp - width_checks/profile-8954.json` from the experiment directory with the authenticated round directory. The two original replay reports had identical bytes.
