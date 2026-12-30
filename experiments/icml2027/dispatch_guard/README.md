# Count shared accelerator commitments through restarts

Use this process-local admission wrapper for new launches. The single dispatch lease, target controller, project checks, resource cap and release verification remain in force. The [earlier operator](../ops/controller.py) is a pinned dependency of the original training and confirmation releases. Calling that module directly misses the restart state.

```bash
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
python -m dispatch_guard ops --private "$PRIVATE" --pilot "$PILOT"
python -m dispatch_guard context --private "$PRIVATE" --pilot "$PILOT" \
    --commit "$REVIEWED_RELEASE" --group decoder
```

These invocations do not dispatch. For a reviewed confirmation operation, use `python -m dispatch_guard confirmation` followed by the original operator arguments. All three controllers acquire the same dispatch lock before reading the shared inventory. Workers continue to use the immutable bytes approved for their experiment. A status read can reconcile terminal receipts and update the private commitment inventory.

## Failure and mitigation

One filtered list omitted a peer during an automatic restart. The live service supports `job_restarting`. Including it restored the full shared inventory. At a previous admission there were two 8-card research jobs, one listed 8-card peer and one missing 8-card peer. An 8-card evaluation joined the queue. Counting the restarting peer puts total commitments at 40 against a cap of 32. The evaluation's billed interval started seven seconds after the older training allocation finished. No recorded execution overlap took active use beyond 32.

The wrapper adds the restart filter, then records the IDs and card counts of known commitments privately. For a missing previously observed job, it calls the scheduler by ID in the same locked inventory check. A terminal receipt releases the reservation. Read failures, unrecognized states on a tracked job, mismatched IDs and reduced active counts stop admission. The recommendation for other processes is to use the same lease. The controller cannot prevent concurrent submissions from unrelated processes or identify a never-seen job missing from its first result. Double-check known peers independently before scheduling.

The [tests](tests/test_commitments.py) exercise the live filter, a missing peer, all four terminal statuses, exhausted allocations, a timeout, a lower reported count, malformed inventory and process-local restoration after an exception. No GPU or scheduler credentials are needed.

## Conflicting observations

A synthetic regression reproduced an accounting failure with a terminal record for an eight-card job, a listing showing that job restarting and 24 other live cards. The old merge could let the terminal cache overwrite the active entry. The guarded path now queries that job directly and blocks admission even when it has just finished. Refresh the inventory under the same lease and reconcile conflicting receipts before retrying. The controller never replaces a ledger's completion receipt in this check. A fresh observation also cannot lower an active count within the same snapshot. Pagination must return the declared number of unique active jobs and a stable total. A scheduling change after the snapshot still requires coordination between writers.

For all shortlisted continuations and restarts use the [Phase C intake](../phase_c_intake/README.md). Calling `ops --restart --submit` directly skips the finalist approvals.

## Duplicate experiment names

An active listing can contain an eight-card job missing from the local ledger. The frozen controller counts those cards but its duplicate check sees only ledger and pilot records. In a [generated example](tests/test_names.py), the unguarded admission of another attempt succeeds with 24 cards still available. The guarded admission checks the current live names as well. It rejects a competing `laland-v2-ic27-<experiment>-<attempt>` even if the number differs, including a restarted job recovered by direct lookup. A similar name belonging to a different experiment remains eligible. A missing or failed inventory cannot be reused.

The guard acts inside the existing single controller process and lease. It leaves worker code and old releases intact. A separate writer could still submit after the observation. This was a synthetic failure during review. No live duplicate was observed or requested.
