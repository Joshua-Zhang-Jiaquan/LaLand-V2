# One reviewed operation on eight H100s

The operations owner runs these commands with the existing `ops` Python paths, one action at a time under the shared dispatch lock. Keep requests, approvals, results and logs outside Git. Preserve the original pilot and standalone long-context hold. The worker cannot submit another job.

## Stage and preview

Use an independently verified commit on the research branch. Stage its private immutable archive before requesting a preview. Staging creates the lease file if necessary and makes no scheduler call.

```sh
python -m confirmation_ops --private "$PRIVATE" --pilot "$PILOT" stage --commit "$COMMIT"
python -m confirmation_ops --private "$PRIVATE" --pilot "$PILOT" smoke --commit "$COMMIT"
```

A preview checks the staged archive, live project template, active jobs, phase balances and approvals without writing private state. It installs the shared restart guard with persistence disabled. Missing receipts require reconciliation. Run previews directly because the outer dispatch wrapper persists observed commitments.

Every submission and inspection requires the persistent dispatch guard. It counts running, queued and restarting jobs against the shared 32-card limit, including other project commitments. Admission rejects an active paired worker that has no matching charged attempt in this ledger. Review the preview and confirm authorization before submitting. Each submission repeats live admission.

## Hardware smoke

```sh
python -m dispatch_guard confirmation --private "$PRIVATE" --pilot "$PILOT" \
  smoke --commit "$COMMIT" --submit
```

The [synthetic worker](../confirmation_qualify/README.md) uses one node for at most 30 minutes, charged to diagnosis. It exercises NCCL, global denominators, stochastic order and restart with generated inputs. It cannot qualify a production width or unlock cases. Retain the scheduler receipt and independently record the completion SHA-256 from the worker log. After the worker exits, run the guarded status command below to reconcile its terminal charge. After a successful reconciled exit, replay the [two-file evidence packet](../confirmation_qualify/README.md#resources-and-release) against that pin and the deployment digest. An existing attempt blocks duplication even after failure. A changed deployment manifest requires fresh hardware proof.

```sh
python -m dispatch_guard ops --private "$PRIVATE" --pilot "$PILOT"
```

## Paired training

The six 200M runs cover candidate and control at seeds 42–44. Admission requires the frozen shortlist and common-cost finalist decision, a reviewed [registration](../confirmation_training/README.md), hardware proof for that release and a new permit for every interval. The CLI cannot choose architectures or approve a scientific comparison.

Use `ledger.store` to archive externally reviewed canonical objects under `$PRIVATE/locks/phase-d/<sha256>.json`. Keep their independently registered digests. The [input schemas](policy.py) require a designation binding the Git commit, deployment digest, smoke completion pin, packet digest, registered intent digest, approved training lock digest and [selection endorsement](../selection_proof/README.md). The `phase-d-operation-v2` field `endorsement` pins the canonical dataclass dictionary from that review. Replay reconstructs the hardware scores and six-run proposal under the dispatch lock before creating the first marker. Every subsequent attempt rechecks the witness, roster and module identity. Each operation binds that designation, run ID, action, wall limit, permit digest and prior inspection digest. Only the first training interval for a run may set `prior` to null.

```sh
python -m confirmation_ops --private "$PRIVATE" --pilot "$PILOT" operation \
  --commit "$COMMIT" --authorization "$DESIGNATION" --operation "$OPERATION"
python -m dispatch_guard confirmation --private "$PRIVATE" --pilot "$PILOT" operation \
  --commit "$COMMIT" --authorization "$DESIGNATION" --operation "$OPERATION" --submit
python -m dispatch_guard confirmation --private "$PRIVATE" --pilot "$PILOT" inspect \
  --run "$LEDGER_ID" --attempt "$ATTEMPT"
```

The first admitted paired submission records the designation in `locks/phase-d/active.json` before creating its attempt directory. All six runs and their 131K development observers must agree with that marker. A preview never commits a designation. A missing marker with existing paired attempts, conflicting histories or an uncertain creation requires operator investigation. Never remove the marker to retry or select another pair. Each worker revalidates its marker, permit and checkpoint lineage before launch.

Every 16K profile, continuation and clean resume must fit the reviewed role duration. Choose role ceilings of 20–2,880 minutes when registering because the operational minimum is 20. Later training intervals require individual approvals for 20–2,880 minutes. Admission protects the unstarted parents and the remaining aggregate allowance for later training inside 2,400 confirmation and 7,500 total GPU hours. Active later attempts count at their reserved duration and settled work at its actual charge. The aggregate allowance is a reserve. The phase and program limits remain hard ceilings.

Each width requires the registered profile and boundary checks. The first profile stops at update 120 and the 16K stage ends at 8,834. The separate 131K development observer follows the successful 65K endpoint at 10,882. Its 20–120 minutes count toward evaluation. For inspection of this observer, add `--observer-receipt "$OBSERVER_SHA256"`. Inspection records a digest only after validating the scheduler receipt, worker exit and output. It never schedules a successor. Failed gates or incomplete attempts stop advancement.

## Verification

Run `bash scripts/icml2027-check.sh` at the repository root. Focused tests use generated inputs, mocked scheduler messages and importlib collection.

## Measuring work across five widths

The [paired launcher](metered.py) keeps the approved optimizer, worker state, data order and restart path. The retained pass uses a [shape counter](matrix_meter.py) for every training update. At the second update of each width the existing trace measures a separate pass followed by restoration. Store both increments for all eight ranks. The replayed address is charged for both passes but adds training positions once.

The [history reader](work_totals.py) checks every step, the short alignment batch, physical order, stage prefix digests, native sampled reports, final checkpoint and actual matched-cost checkpoint. The [closure](../paired_closure/README.md) requires verified terminal boundaries before using the result. Both endpoints use one per-arm work digest. A missing rank, unsupported attention backend, absent sample or changed prefix prevents closure.

Report logical matrix FLOPs with two operations per multiply-accumulate and the [fused attention convention](../training/attention.py). Count teacher work, recomputation and backward products. This measure excludes nonmatrix arithmetic, communication, data movement, validation, serving and any aborted execution outside an admitted history. It cannot measure hardware instructions. The trainer clock includes profiling and the observer. Scheduler billing also accounts for provisioning and failed attempts. Keep all three measures separate. Recheck production throughput at every width because observation itself has a cost.
