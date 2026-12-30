# Corroborating a 524K cost checkpoint

This offline check asks whether the charged update sequence and the observed development checks independently identify the same first crossing as the frozen trainer. It handles one completed Phase D arm at a time. It never chooses a checkpoint, changes a clock, or approves a pair.

Call `cost_witness.verify(packet, expected=approved_sha256)` on an independently reviewed, case-free projection. A successful result returns the original step and recorded hours, the first post-evaluation step at or above target, and the number of clean pauses. A `ValueError` means this additional check could not corroborate the result. Report whether the source records conflict or the timing alone is inconclusive. The original trainer pin and registered comparisons remain authoritative. Keep the original receipt and record the reason. Never replace it with another crossing.

## What the independent check establishes

[Rank zero](../confirmation_training/worker.py) samples trainer hours after the update and before development. The [decision](../long_training/worker.py) protects the first hit and forces a full check. [Recording](../staged_training/worker.py) prices the step after evaluation and before the write. The exact pre-evaluation scalar does not appear in the history. The registered [comparison](../phase_d_parent/replay.py) uses the protected step and its recorded price.

Let H be the post-evaluation hours of an update. Its decision time is at most H and at least the most recent preceding charge on the same cumulative clock. A replay charge precedes that update's decision. A clean restart inherits the prior exit and adds the admission charge. Consequently the first decision at or above target can only occur on the first H reaching it or the following update, if one exists. Clock bounds alone can leave both possibilities open.

The check masks the claimed step and all sidecar pin fields. It tests every candidate from 11,649 through 11,778 and the possibility that the decision never hit. Each candidate must satisfy the clock bounds and reproduce the complete evaluation inventory.

* Steps 11,650, 11,770 and 11,778 require full checks. The 262K endpoint also has a second 131K gate. Its cost is already included in H.
* Steps 11,651 and 11,652 require checkpoint and restore. They force no development by themselves. Step 11,776 normally has an ordinary evaluation. A cost hit upgrades it to full. A pause adds a save, restore and clean exit without adding retrieval.
* This scope requires the one-hour alarm already fired and the registered 128 and 512 pins behind the slice. A new off-grid full check therefore needs the target trigger.

This independent routine needs a unique 524K hit to compare the sidecar and selected payload. For example, if only the terminal H reaches target, its mandatory evaluation can look identical with or without a hit. Without a preceding charge at or above the target, independent corroboration fails. The checker does not estimate missing time from throughput or use the original pin to resolve ambiguity.

## Evidence the caller must verify first

The helper reads no files. It assumes a trusted custodian has authenticated the original worker and archive, frozen registration, role and seed, approved permits, scheduler receipts, clean exits, restores, gate and profile approvals, and paired closure evidence. Apply the original [grant and prefix checks](../confirmation_training/admission.py), [crossing and admission receipts](../confirmation_training/receipts.py), [terminal review](../paired_closure/history.py) and [training and cost replay](../confirmation_ops/work_totals.py). Reconcile the full histories and every attempt, including the entire prefix through step 11,648 and the original one-hour pin. Reject unexpected releases, rewritten prefixes, failed attempts and missing files.

Independently seal the complete file inventory, including every sidecar and development artifact in this slice. The [checkpoint store](../training/store.py) can prune older ordinary payloads while leaving their JSON sidecars. Verify all retained payloads against their sidecars and embedded metadata. Require the protected checkpoints, including the selected and terminal payloads. Reconcile development markers, causal values, report contents and counts privately before reducing to the fields below. Never infer a negative marker from a missing artifact alone.

Use the independently signed or otherwise approved digest of the projection. `digest(packet)` is SHA-256 over sorted, compact ASCII JSON without a trailing newline. Computing it from an untrusted input during review gives no authentication. The caller must validate the signatures, receipt-to-projection binding, original bytes and absence of unreported events. The helper cannot establish those facts from a digest alone.

## Exact packet fields

Use plain JSON types, original unrounded trainer H100-hours and lowercase hex digests. Preserve the target's registered numeric representation. Supply ascending lists with no duplicates. Charges use their original append order.

| Field | Projection from verified evidence |
|---|---|
| `review_sha256` | Digest of the independent evidence inventory and approval for this arm |
| `target`, `alarm` | Registered trainer hours greater than one and at most 400, plus the original one-hour crossing step before 11,649 |
| `pin`, `terminal` | Original crossing row restricted to `step hours sha256` and the separate terminal checkpoint digest |
| `training` | Steps 11,649–11,778 from the committed history with `step width hours dev`. Here `dev` is a Boolean indicating that the row contains a verified development result |
| `costs` | From the step 11,649 update through the terminal exit inclusive. Keep `step hours event attempt`, plus `grant_sha256` on exits and `checkpoint_sha256` on restores. Preserve 32-character attempt IDs |
| `checkpoints` | Every published sidecar in the interval with `step hours sha256 pins cost_steps` and `grant_sha256` from its active grant. Preserve complete pin lists and maps |
| `development` | Each saved report with `step hours span retrieve rows trials constructed linked promotion sha256`. Derive step from the filename and hash the file. Use array lengths for the four counts, including the number of linked records or zero when absent. Use null for absent promotion |
| `repeat` | The second gate file at step 11,650 with `span retrieve rows trials constructed linked sha256`. Verify its passage through the original gate review |

Repeat the check on all six arms. Pairing, exposure bands, the 2% ceiling, resource limits and scientific gates remain with their existing reviewers. An offline review can retain the approved deployment digest. Adding any new Python file to a deployed [release manifest](../confirmation_ops/ledger.py) changes its digest and requires [matching hardware evidence](../confirmation_ops/mission.py).

## Generated tests

~~~bash
cd experiments/icml2027
python -B -S -m unittest discover -s cost_witness/tests -v
~~~
