# One reviewed operation on eight H100s

The operations owner runs this CLI in the research checkout with the existing `ops` Python paths. Every invocation takes the shared exclusive dispatch lock, validates the project template and reconciles reservations against the live scheduler. The worker never submits jobs. The original pilot and standalone long-context hold stay in place. Keep all paths, requests, approvals, private evidence and logs outside Git.

## Hardware smoke

The [synthetic worker](../confirmation_qualify/README.md) needs one node for at most 30 minutes, charged to diagnosis. This exercises NCCL, global denominators, stochastic order and restart with generated inputs. It cannot qualify a production width or unlock cases. Run once per deployment manifest. Use an independently verified Git commit on the research branch.

```sh
python -m confirmation_ops --private "$PRIVATE" --pilot "$PILOT" smoke --commit "$COMMIT"
```

The default performs admission checks and can materialize a private read-only source snapshot. It makes no scheduler submission. The owner repeats the command with `--submit` only after reviewing the dry run and the other project commitments. The second invocation rechecks availability. Keep the job receipt and record the completion SHA-256 from the worker log separately. After a successful, reconciled exit, replay the [two-file evidence packet](../confirmation_qualify/README.md#resources-and-release) with that pin and the release digest from admission. An existing attempt for the same release blocks duplication even after failure. Diagnose an uncertain outcome before any further work.

## Paired training

This path is reserved for the six 200M runs with seeds 42–44. It requires the frozen shortlist and common-cost finalist decision, a reviewed [registration](../confirmation_training/README.md), passing hardware evidence for that exact release and a new permit for every interval. The approval is external. No CLI operation nominates architectures, prepares a scientific lock or selects a comparison by performance.

Use `ledger.store` to archive already reviewed canonical objects under `$PRIVATE/locks/phase-d/<sha256>.json`. Keep their independently registered digests. The input schemas live in [policy.py](policy.py).

* The designation binds the Git commit, deployment manifest digest, smoke completion pin, packet digest, registered intent digest and approved training lock digest.
* Each operation binds its designation, scientific run ID, action, wall limit, permit digest and the previous successful inspection digest. Only the first interval may omit a predecessor by setting `prior` to null.
* Every training period requires a legal cursor and checkpoint lineage. The separate 131K development observer follows a successful 65K training interval. A failed or incomplete attempt, a skipped profile or a failed gate stops progression. Actual admission verifies each record against its digest and reconstructs the command again inside the worker.

```sh
python -m confirmation_ops --private "$PRIVATE" --pilot "$PILOT" operation \
  --commit "$COMMIT" --authorization "$DESIGNATION" --operation "$OPERATION"
python -m confirmation_ops --private "$PRIVATE" --pilot "$PILOT" inspect \
  --run "$LEDGER_ID" --attempt "$ATTEMPT"
```

As with the smoke, an authorized submission requires `--submit`. For inspection of the separate observer add `--observer-receipt "$OBSERVER_SHA256"`. Inspection records a digest only after validating the scheduler receipt, worker exit and output. An inspection never schedules a successor. A changed release requires an independent review and fresh hardware proof.

## Verification

Run `bash scripts/icml2027-check.sh` at the repository root. Focused tests use mocked scheduler messages and generated inputs. The global suite uses importlib collection because independent packages can share test filenames.
