# Watch the first matched-cost checkpoint

The matched-cost comparison uses the **first publication at or above the registered target**. It must be no more than 2% over that target. The corresponding post-update price includes one historical teacher preparation charge where applicable. The [final cost audit](../finalist_dev/clocks.py) is authoritative. The tools here report timing and forecast uncertainty. They have no scheduler, pause or checkpoint writer.

## What the existing screens show

The [December 30 timing file](../../../results/icml2027/qualification/clocks-dec30-24.json) covers the 18 qualified comparison screens among the first 24 verified endpoints. The other six historical runs selected the objective. Two independent builds from the private logs produced identical files. They matched all four estimates from [the registered clock calculation](../nomination/clock.py) in every row. The table reports medians of per-arm estimates in seconds on eight H100s.

| Decoder | Screens | Ordinary update | Extra time at regular evaluation | Following save | Extra time at final evaluation |
|---|---:|---:|---:|---:|---:|
| Masked | 14 | 1.262 | 17.978 | 7.790 | 32.615 |
| Autoregressive | 4 | 1.450 | 3.593 | 7.998 | 44.159 |

The two decoder groups contain different model designs. An ordinary update and a full evaluation are different workloads. Do not infer a decoder speed advantage from these medians. The evaluation and save estimates are residuals of logged clock increments. They can include other work at the same boundary. The paired S27/S28 estimates for regular evaluation are 44.91 and 44.57 seconds. The corresponding S29/S30 estimates are 2.26 and 2.24 seconds. A projection using only ordinary update time can miss a publication window. The 512-step endpoint has a different workload from regular development updates.

## Observe an approved continuation

Use the [complete roster review](../nomination/README.md) and [approved Phase C intake](../phase_c_intake/README.md) first. Use the common project Python paths. Read the clock once at a time. The command takes both approval digests, obtains the fixed target from the reviewed shortlist and verifies the original screen logs against the proposal.

```sh
python -B -m crossing_review.live --private "$PRIVATE" --pilot "$PILOT" \
  --approval "$REVIEWED_PROPOSAL_SHA256" --shortlist "$SHORTLIST_SHA256" --name "$RUN"
```

* Check the actual publication record before considering a pause. The comparison uses the price **before** that publication's write. The save itself advances the next update. If the post-write or exit timestamp is known it supersedes the corresponding estimate. S23 and S24 add the 0.477378 trainer H100-hours of teacher preparation once. The student's own clock already includes teacher forward passes.
* `first_publication` reports an observed crossing. `projected_crossing` uses future grid and alarm costs. `pause_range` quotes each possible off-grid pause independently up to the first projected grid crossing. It assumes the pause signal is sampled at that exact update. A pause alone does not force an additional development score. A retention pin alone cannot create a checkpoint.
* If the latest update is known to be publishing an off-grid pause, pass `--pending-pause`. Routine 128-step boundaries are detected from the logs. A pending write is never a completed publication. While resuming, quote explicit future startup cost in trainer H100-hours with `--restart-hours`. Zero models uninterrupted progress. Any completed restart cost is already reflected in the observed clocks.
* Reread partial or moving logs. The monitor rejects missing events, reused attempts, unaligned steps, changed screen prefixes and malformed approvals. It cannot observe a forward pass in flight, predict scheduler and storage delays, verify the actual payload or ensure a signal arrives in time. If the first publication is late, preserve the failure and stop using that trajectory for matched-cost selection. Never substitute a later save.

The [live adapter](live.py) is for the 512 to 2,048 continuation only. The [original monitor](../nomination/monitor.py) provides a trailing-rate view. Recheck both and follow the [retention and handoff instructions](../phase_c_intake/README.md) on any stop or resume. Keep equal-position results alongside matched-cost measures.

## Reproduce the archived comparison

From `experiments/icml2027` run the following. The public audit verifies the digest, identities, decoder counts, preparation charges and medians. Rebuilding the estimates also requires the original private logs and contemporaneous nomination preview.

```sh
python -B -S -m unittest discover -s crossing_review/tests -q
python -B -S -m crossing_review.anchors --verify ../../results/icml2027/qualification/clocks-dec30-24.json \
  --sha256 23a4d01a9f3eafcd9ed7f870104f873584cc33da5b15fbf85931a442763e153c
python -B -S -m crossing_review.anchors --private "$PRIVATE" --preview "$PREVIEW" > "$NEW_FILE"
```

No target time, model or eligibility exception was selected in this check.
