# Admit one Phase C continuation

Use the reviewed source checkout for this controller and the original screen release for its worker. This package has no training code. It extends a selected 200M seed-42 run from step 512 to 2,048. Each attempt uses eight H100s for at most 210 minutes, reserving 28 GPU-hours. The original recipe, data order, optimizer horizon and teacher stay fixed.

Use this intake for **every** Phase C launch and resume. A bare `ops --restart --submit` lacks the shortlist and approval checks. This wrapper accepts neither flag and rejects an earlier finalist attempt without a reviewed operation in its manifest. It cannot prevent someone with direct scheduler access from using another tool.

## Review and storage

1. Reconcile prior receipts through the [shared guard](../dispatch_guard/README.md). Keep the existing dispatch lock, original request template and pilot receipt. Use canonical absolute paths on private storage. Set `PYTHONPATH` as documented by the guard.
2. Complete the [nomination review](../nomination/README.md) before continuing any arm. Preserve the authenticated proposal, original aggregate screen reports, complete clock files, step-512 payloads, teacher receipt when applicable and original release directories. Never overwrite `screen/reports` with later aggregates.
3. Independently record the canonical digest of the **entire approved proposal** as `REVIEWED_PROPOSAL_SHA256` and the canonical digest of its nested `shortlist` as `SHORTLIST_SHA256`. Use `evaluation.long_context.digest` on parsed JSON objects. The latter equals the proposal's `commitment` field. The earlier preview digest serves another purpose. The proposal still carries `operator_review_required=true`.
4. Stage the proposal at `$PRIVATE/locks/phase-c/$REVIEWED_PROPOSAL_SHA256.json`. Keep this directory private and retain every reviewed input. Independent review of the published commit and scheduler receipts provides provenance. The operator controls these files. A digest alone cannot establish who approved the contents.

## Preview and operation

These two commands perform read-only local checks and scheduler queries under the shared dispatch lease. Both traverse the same frozen controller path as dispatch through the eligibility check. A missing receipt or charge blocks admission.

```bash
python -m phase_c_intake --private "$PRIVATE" --pilot "$PILOT" preview \
  --approval "$REVIEWED_PROPOSAL_SHA256" --shortlist "$SHORTLIST_SHA256" --name "$RUN"
```

Independently review the returned `operation` object. Verify the arm, expected attempt, source, cursor, retained checkpoints, cumulative clock, storage, protected steps and remaining resources. Keep just that object at `$PRIVATE/locks/phase-c/$OPERATION_SHA256.json`, where `OPERATION_SHA256` is its independently confirmed canonical digest. Save all prior approvals. A changed cursor, prior pins, release, earlier attempt or roster requires a fresh review.

```bash
python -m phase_c_intake --private "$PRIVATE" --pilot "$PILOT" operation \
  --approval "$REVIEWED_PROPOSAL_SHA256" --shortlist "$SHORTLIST_SHA256" \
  --operation "$OPERATION_SHA256"
```

Only append **`--dispatch`** to the second command after explicit approval for that single attempt. The live path rechecks inventory, omitted peer restarts and charged plus reserved hours. It enforces the existing 32-card cap, 500-GPU-hour finalist budget and total research ceiling. It records the shared commitment inventory, fixes `active.json` exclusively, unions required retention pins into the existing list and binds the approved operation to the scheduler command through the manifest. A failed dispatch can leave these writes in place. Reconcile uncertain requests before considering any retry. Keep the active shortlist fixed even after a failure.

The lease covers cooperating controllers. A scheduler omission of a never-observed job or a concurrent direct submission remains possible. The worker stays byte-for-byte frozen. Preserve exclusive control of the shared files while the attempt is queued and running.

## Reconstruct the decision and price both inventories

The [ranking replay](review.py) reconstructs all completed reports from the original public aggregates, including models outside the proposed list. It checks the report digest, recipe, profile qualification, text and linked loss, net counts and training rate before applying the registered order. Keep the entire 512-step aggregate set available. A changed score for an excluded arm can change the shortlist.

The [continuation check](preserve.py) rebuilds the private report at 512 and the report prefix on later restarts. It preserves inputs that the trainer cannot regenerate, including per-attempt sampling data. The full terminal report must still be reproducible at step 2,048. Keep every approved operation and its private inputs until terminal readback.

Both the training and scoring paths check [capacity and billing](reservation.py) twice on dispatch. The first inventory retains observed peers across source and payload checks. The last inventory recovers any omitted peers by ID. Missing attempt records, untracked live campaign jobs, ambiguous prices, inconsistent GPU counts and exhausted phase budgets block dispatch. Active pilots and ledger jobs reserve the greater of elapsed time and requested duration. Closed jobs use actual time. Continue to reconcile work outside scheduler visibility separately.

## Check the cursor again after queueing

A reviewed step 512 can sit in the scheduler queue. During that interval a missing or empty `latest.json` would let the original trainer choose its fresh-run path. A stale nonempty pointer could instead select an earlier step. Either could rewrite training history before comparison. We identified this possibility by code review. No finalist launch or data loss was observed.

Version 3 of the intake combines the [original preflight](prelude.py) and [evidence checks](queued.py) at worker entry for every finalist training request. The command pins both the attempt manifest and the preflight source. An isolated Python interpreter reads and checks those bytes before running the preflight. This requires no working checkout on the node. Screen and evaluation commands retain their published form.

1. Match the approved operation, active roster, template, release files and previous scheduler ledger. Check the original worker before starting it.
2. Recheck the tokenizer wheel, the Nex and long-development release receipts and any teacher payload or annotation file. The frozen trainer remains responsible for its actual data reads.
3. Match the exact, nonempty latest pointer to the reviewed step and sidecar. Hash the current payload again. Check the execution profile, both raw histories, status, protected steps, prior payload presence and sidecar digests, pause markers and file locations. The complete intake checks all retained payloads individually.
4. Recheck the original aggregate, development files, first execution replay and previous GPU samples against their approved bytes. If the first eligible cost crossing predates the current cursor, also hash its payload and compare it to its pinned sidecar.
5. Only then invoke the original shell with its original arguments. It takes the existing worker lock. The preflight cannot prevent a competing writer changing the files after inspection. Maintain exclusive custody between inspection and restore and throughout the attempt.

A refusal happens before the trainer exit handler runs. Preserve the failed attempt, obtain its terminal scheduler receipt and charge it. A missing trainer exit here cannot authorize a retry. Apply the failed-attempt review before taking further action. Operations prepared for the earlier intake need fresh review under version 3. Keep that version fixed for the cohort.

## Pauses and matched cost

Use [the nomination monitor](../nomination/monitor.py) with the reviewed shortlist and the active training log to watch the projected crossing. An operator can request a normal clean pause if the grid is projected to miss the window. The monitor is an estimate. No intake command creates or clears a pause. Reconcile the scheduler exit, preserve the checkpoint, review the pause and clear the per-run marker only when ready to resume. A stale marker could trigger another update and immediately pause the worker again.

The intake verifies the original 512-step prefix, every later exit, all retained publications from 512 onward, release and recipe identities, payload hashes and complete AdamW counters. It preserves previous pins, the 128-step grid and extra clean pause steps before resuming. Allow disk space for at least 13 grid checkpoints plus additional publications. Full receipt verification reads those payloads and can take time.

The first published checkpoint reaching the registered cost is binding. The comparison uses cumulative post-update trainer GPU-hours plus the registered teacher preparation once. It permits at most 2% overshoot. The time billed by the scheduler is tracked separately. A missing chosen payload, overshoot, unfinished attempt, or extension that cannot meet the window stops the normal path. Preserve the evidence for the separate held or failed review. Never move the target or substitute a later checkpoint.

## Terminal handoff

After scheduler reconciliation at 2,048, verify the final attempt under the same lock without scheduler queries.

```bash
python -m phase_c_intake --private "$PRIVATE" --pilot "$PILOT" terminal \
  --approval "$REVIEWED_PROPOSAL_SHA256" --shortlist "$SHORTLIST_SHA256" --name "$RUN"
```

Keep the result private. It supplies ordered matching-cost and terminal checkpoint paths and hashes, with one entry if the two coincide. Retain the separate terminal evidence digest. Repeat for each finalist. Use the [finalist worker](../finalist_worker/README.md) through its own reviewed, guarded score command. It measures deployed serving cost separately. Reconcile the terminal aggregates and full measurement packet through [the finalist review](../finalist_dev/README.md) using the same shortlist commitment. Intake never selects by score, grants confirmation access or opens a held-out case.

## CPU tests

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" \
  python -m pytest -q experiments/icml2027/phase_c_intake/tests
```

The fixtures use generated records, inert release files, synthetic schedules and a memory-only scheduler. A separate tiny CPU model exercises actual saved AdamW counter replay. These checks do not demonstrate a live scheduler launch, availability, measured serving cost or scientific performance.

## Checkpoint custody

The intake maps every retained step from 512 through the current cursor on CPU. It verifies the payload SHA-256, compares the embedded metadata with the sidecar, reconstructs the model layout on the meta device and checks the AdamW parameter groups, moment layouts, learning rates and counters. The terminal evidence commits every retained sidecar digest, including the first matching-cost publication. No check here establishes that the numerical values of intact weights are optimal or retrains a step.

After step 512 a publication outside the 128-update grid must coincide with a trainer exit, an explicit recipe step or a verified hour crossing stored by the worker. An external retention list can preserve existing files. It cannot schedule a new off-grid save. A separate [development replay](../retention_review/README.md#optimizer-rehearsal) uses the published weights and recipe hashes before any shortlist exists.

## Import order for the sparse control

On the December 30 host, the fresh S37 preview attempted to import PyTorch's attention bias helper for the first time inside the meta-device context during the optimizer layout check. This triggered a circular import in `torch._dynamo`. Import `controls` first in the CPU verification process. The following command runs the unchanged intake module with its usual arguments.

~~~sh
python -B -c 'import controls, runpy
runpy.run_module("phase_c_intake", run_name="__main__", alter_sys=True)' \
  --private "$PRIVATE" --pilot "$PILOT" preview \
  --approval "$REVIEWED_PROPOSAL_SHA256" --shortlist "$SHORTLIST_SHA256" --name "$RUN"
~~~

Keep this import order when independently verifying the same operation or reading the terminal packet. No model, optimizer, source pin or admission check changes. An import failure alone is insufficient to infer whether a dispatch occurred. Reconcile the ledger before any retry.
