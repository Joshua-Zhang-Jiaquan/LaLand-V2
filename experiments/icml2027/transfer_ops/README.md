# One reviewed seed-45 transfer operation

This adapter runs one authorized interval on eight H100s. The two fresh 1B arms have the identities derived by [transfer registration](../transfer_training/README.md). They share the same seed-45 schedule and retain the approved objectives. A separate [untrained calibration](../transfer_qualify/README.md) must first pass on both architectures, in packed and streamed mode. Neither that experiment nor a development observer can replace a production training profile.

## Preconditions and trust

* Use the existing private campaign, original training template, shared dispatch lock and original pilot paths. The standalone long-context hold must be present. A pause prevents admission.
* Use an independently reviewed commit already on the research branch. Its existing immutable archive must contain the complete dependency set including `dispatch_guard`, `transfer_ops`, `transfer_qualify`, `transfer_training`, `confirmation_ops` and the frozen worker. The controller verifies Git ancestry, stored bytes and the deployment manifest. The worker checks the exact archive without using Git.
* The [eight-H100 hardware smoke](../confirmation_ops/README.md) must have passed on that release. A transfer reservation additionally requires a successful, independently reviewed three-seed 200M confirmation. Preparation of a 1B pair requires the paired serving and distant-recovery audit. There is no access to the sealed cases in this adapter.
* An operator receives the authorization digest and a distinct operation digest from the independent reviewers. All decisions, clocks and provenance remain external. A digest authenticates bytes only if its source is trusted. A party who controls all approving digests, scheduler credentials and storage can replace those trust anchors. There is no local signing authority or automatic promotion.
* Store canonical JSON records as `$PRIVATE/locks/transfer/<sha256>.json` with owner-only permissions. Require mode 0700 for the record directory and 0600 for each regular file. No links. Use `long_training.contract.digest` and `canonical` for record identifiers and bytes. Files, jobs and attachment paths stay outside Git. A later operator should compare each independently issued digest against the original record, including the separate scheduler acknowledgement returned at dispatch.

## Reviewed reservation

A calibration allocation has this schema. The protocol value for operation records is `seed45-operation-v1`.

| Field | Meaning |
|---|---|
| `protocol` | Adapter protocol |
| `commit`, `release` | Full Git revision and SHA-256 of the exact deployment manifest |
| `template`, `hardware` | Canonical digest of the original scheduler request and independent smoke completion digest |
| `scratch_id` | Independent 64-hex identifier for an empty private directory under `$PRIVATE/transfer/calibration` |
| `window` | Two integer Unix seconds specifying the earliest start and latest finish |
| `minutes`, `path_seconds` | Reserved scheduler minutes per job and measured worker deadline in seconds. Include time for preflight, startup and finalization. |
| `decision_sha256`, `producer_sha256` | Independent confirmation handoff and frozen producer software digests |
| `runs` | The two registered transfer IDs indexed by `candidate` and `control` |

Store the reviewed allocation first. Pass its digest in the producer permit's `window.allocation_sha256`. Bind the same absolute scratch root with `digest(str(root))`. The permit must include the exact approved confirmation registration, aggregate review, handoff, and frozen calibration source and input identities. Keep the original scratch root intact through final replay. The operator supplies the original permit bytes at their digest in the transfer record directory.

A calibration designation contains exactly `protocol`, `kind="calibration"`, `commit`, `release`, `template`, `hardware`, `allocation` and `calibration_permit`. The last two fields are the independent record digests above. This designation can admit only the four calibration operations. Each successful inspection binds the original producer receipt, the reviewed operation and the paid scheduler job.

## One operation

The operator supplies a separate externally reviewed record for each interval.

| Field | Required value |
|---|---|
| `protocol`, `approval` | Adapter protocol and independently issued designation digest |
| `kind` | `calibration`, `train` or `development131` |
| `run` | The exact authorized `t…-s45` scientific run ID |
| `slot` | One producer slot for calibration. Use JSON null for the other operations. |
| `permit` | Digest of the calibration permit, training grant or independent observer plan |
| `minutes` | Maximum runtime in whole minutes. The minimum is 20. The maximum is 120 for the observer and 2,880 for training and calibration. Calibration uses its exact reservation. |
| `prior` | Previous verified inspection digest in this timeline, or null for its first operation |

Calibration uses one sequential timeline across the pair in order `candidate-packed`, `candidate-stream`, `control-packed`, `control-stream`. Reconcile and independently inspect each job before the next. Use the [producer's four-envelope assembly and verification](../transfer_qualify/README.md) with the original scratch root and externally pinned envelope digests. Preserve `calibration.json` and all four receipts. No generated student checkpoint is retained.

Production uses one timeline per scientific arm. The first training period has `prior=null` even though its work directory follows that arm's two calibration attempts. Its authorization directly pins all four paid calibration inspections. Later intervals require the previous successful inspection on the same arm, including the separate 131K observer. After a clean pause only the next step through the unchanged stop can be approved. A stale release, skipped profile, failed gate, missing output, duplicate operation or ambiguous scheduler response blocks reuse. An interrupted submission must be reconciled with the scheduler before any new operation. Never repeat an uncertain create request.

## Production approval

Retain the calibration designation fields. Change `kind` to `training` and add all five fields below.

| Additional field | Authenticated source |
|---|---|
| `calibration_approval` | Original calibration designation digest |
| `inspections` | Four inspection digests indexed by producer slot |
| `pins` | The exact seven [transfer registration commitments](../transfer_training/README.md#independent-pins) |
| `approved` | Independent digest of the two-arm transfer descriptor |
| `window` | Two integer Unix seconds covering at most five days |

The calibration permit must carry the same 200M registration, review and decision as the training packet. The producer replays all four profiles in a CPU subprocess under the original archive. The exact calibration debit is the sum of those four independently inspected scheduler runtimes in milliseconds multiplied by 8 and divided by 3,600,000. Register this value in `budget.charged_transfer_hours`. It is already in the shared scheduler ledger. Do not charge it again. The controller checks the frozen teacher path and digest only when the registered student needs its targets.

For independent review, `mission.proposal(ctx, run_id, width, until, checkpoint=..., clearance=..., qualification=...)` returns an unsigned training grant candidate and its digest. The context is a verified `campaign.Campaign.load(private, source, release, template, authorization, pilot=pilot)` with a production designation. The helper writes nothing. It does not issue an operation or authorize execution. A reviewer must inspect the full prior history, approve the grant and separately pin the new operation. Use the original [131K observer](../long_dev131/README.md) plan after step 10,882.

| Width | First update | Profile stop | Stage end |
|---:|---:|---:|---:|
| 16,384 | 1 | 120 | 8,834 |
| 65,536 | 8,835 | 8,954 | 10,882 |
| 131,072 | 10,883 | 11,002 | 11,394 |
| 262,144 | 11,395 | 11,514 | 11,650 |
| 524,288 | 11,651 | 11,770 | 11,778 |

Each profile includes the native step-2 replay, 20 warmups and 100 measurements. Review current throughput, memory headroom, forecast and remaining funds before every continuation. Only eight updates remain after the final profile. The original optimizer, objective, RNG schedule, checkpoint writer and development checks remain in force. By default, worker outputs stay under `$PRIVATE/transfer/pairs/<authorization>`. The adapter cannot start an independent 524K test.

## Optional separate volume for a new production pair

The [storage projection](../retention_review/README.md#space-remaining-after-23-verified-screens) leaves a possible shortage after confirmation. A storage choice applies to both new 1B arms from the first grant. Neither an existing run nor a confirmation checkpoint is moved. The default remains `$PRIVATE/transfer/pairs/<authorization>`. A runtime path argument, environment variable or symlink cannot select a second location.

For a new pair only, a production designation may include `output_store`. This is the independently verified digest of a private canonical JSON record kept with the other locks. The record has exactly the following fields.

| Field | Content |
|---|---|
| `protocol` | `seed45-output-store-v1` |
| `base` | Existing canonical absolute path to a dedicated, owner-only directory on the reviewed volume |
| `marker` | Digest of the canonical bytes in `.laland-transfer-store.json` in that directory |
| `release`, `allocation`, `calibration_approval` | The same three commitments as the production designation |

Provision the base and its marker independently. The marker has protocol `seed45-store-marker-v1` and a unique lowercase 64-hex `store_id`. The marker has mode 0600 and a single link. The base and the pair directory have mode 0700. Keep the base separate from private campaign files, the pilot, the checkout and the deployment. Do not include the production authorization digest in the store record. The authorization commits to the store, then its own digest names the pair directory. Provision `<base>/<authorization>` after the authorization has been issued and before its first use. Leave the stage directories absent on fresh admission.

Both arms share this root. The `parent16`, `parent65`, `preflight` and `staged` trees include their local locks, costs, status, restart points and observations. The shared ledger, campaign pause, approvals, hardware records, calibration scratch, teacher, data and standalone hold remain at the original locations. Use `ctx.completed(witness, expected=...)` for final review under this authorization. It rechecks the chosen store before calling the existing pair verifier. The controller, worker and training ranks use [one resolver](store.py). A missing directory, a changed marker or a different authorization fails validation. Missing data are never retried against a different root.

The marker identifies provisioned bytes. It cannot establish the physical identity of a filesystem, reserve space or prove that ranks see the same files. During hardware qualification, check the same mounted path and marker from each worker and verify private visibility, shared locking, atomic rename, recovery, free quota and write performance. Include the entire pair, concurrent temporary files, additional recovery points and other jobs in the space estimate. Keep those measured admission decisions separate from later accounting and readback. The release containing this resolver must go through the normal smoke and calibration before use.

## Controller and inspection

Use the existing research checkout and its normal Python paths. The following invocation is read-only. It verifies the deployment and queries the scheduler under the shared exclusive lock.

```sh
python -m transfer_ops --private "$PRIVATE" --pilot "$PILOT" operation \
  --commit "$COMMIT" --authorization "$AUTH" --operation "$OPERATION"
```

Only the authorized operator adds `--submit` after reviewing the dry run. The second invocation repeats admission. It creates at most one request. Retain its job ID, three-digit attempt and `acknowledgement_sha256` separately. Obtain the independent evidence digest from the worker output for a calibration slot or the 131K observer.

```sh
python -m transfer_ops --private "$PRIVATE" --pilot "$PILOT" inspect \
  --commit "$COMMIT" --authorization "$AUTH" --operation "$OPERATION" \
  --attempt "$ATTEMPT" --acknowledgement "$ACK" --evidence "$RECEIPT"
```

For a training interval omit `--evidence`. Inspection compares the live scheduler job with the original request and acknowledgement, requires a clean worker exit and verifies native artifacts. Retain the resulting inspection digest for independent review. When both arms finish together, inspect them in either order. Any completed interval still missing inspection prevents a new submission. Only the operator invokes the next command.

All calibration, training and independent observer jobs debit the transfer phase under their two scientific IDs. Active reservations use the full scheduler timeout. A running pilot retains its own remaining reservation. The phase limit is 1,600 H100-hours and the shared research limit is 7,500. Each launch needs eight free slots under the 32-GPU cap, counting active and queued jobs in all projects visible through the original workspace's operator inventory. The shared dispatch guard retains previously observed commitments through scheduler restarts and checks omitted jobs against scheduler evidence. Dry runs leave the stored inventory unchanged. The adapter cannot see other accounts or workspaces. The operator must reconcile external commitments and prevent concurrent submissions outside the shared lease. Scheduler billing, training hours, calibration, and the two independent development clocks are separate quantities. Passing the hardware profile gives no trained quality or serving result.

## Synthetic verification

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest --import-mode=importlib \
  -p no:cacheprovider -q experiments/icml2027/transfer_ops/tests
```

The scheduler, external reviews, timing, device receipts and charges in these tests are invented. A three-by-three CPU network exercises the native grant, optimizer, checkpoint, pause and restart paths. No test is evidence of a real H100 qualification or a successful transfer.
