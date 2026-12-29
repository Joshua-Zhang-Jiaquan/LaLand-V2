# Case-free transfer registration and receipt replay

This package verifies a prospective pair of fresh 1B students at seed 45 after a successful, independently reviewed 200M confirmation. It contains no launcher, scheduler hook, approval service, corpus loader or lock writer. It grants no access to evaluation cases. Inputs to registration are public protocols, measurements, commitments and aggregate reviews. The later receipt reader needs only independently authorized training artifacts.

The implementation depends on the [frozen paired runtime](../confirmation_training/README.md) in `5f294af`, [preflight reviewer](../transfer_readiness/README.md) in `10bc677` and the pinned [claim audit](../claim_audit/README.md). The version is `paired-transfer-v1`. The historical releases stay unchanged.

## What each check establishes

| Check | Required observation | What stays open |
|---|---|---|
| 200M lineage | The six independently registered 200M training arms, the complete paired review, an external transfer decision and the matching independent serving and distance audit | The custodian authenticates identities, signatures, chronology, original measurements and sealed-panel replay outside this library. |
| Synthetic transfer calibration | Both exact student topologies, each with packed and streamed 16K execution. The check uses the step-2 replay and 100 synchronized measurements after 20 warmups. | This prices untrained execution. It gives no evidence of trained accuracy, serving performance or real long-stage throughput. |
| Prospective clock | Explicit long-rate assumptions per arm, a predeclared target with comparable 524K exposure and the transfer allocation including prior charges | Hardware rates, billed time and available capacity must be checked again. There is no live account check here. |
| Production receipts | Every actual stage profile and boundary, protected checkpoints, 131K observer, fixed seed-45 order and both 10B endpoints with authoritative cost crossing | The trained transfer pair still needs both evaluation bases, the serving comparison, independent review and budget reconciliation. One seed supports document uncertainty only. |

## Independent pins

Use the canonical digest `long_training.contract.digest` for JSON objects. Raw file digests are SHA-256 over the exact file bytes, including the source manifest itself. The registration module expects the separately supplied `Pins` fields below. Retain the original signed, time-ordered records outside the verifier.

| Field | Authenticated input |
|---|---|
| `registered` | The public seed-45 comparison intent under `confirmation.contract.intent_id`. Exclude private case pins and any worker extension. |
| `expected` | The entire case-free transfer packet. |
| `handoff` | The external 200M decision under the original paired contract. Its `review_sha256` commits the complete aggregate paired review. |
| `confirmation` | The association returned by `confirmation.attestation(prior, review, handoff, audit)` under independent custody. It binds the six-run lock, public registration, reviewed protocol, evidence, decision, review, independent audit and audit code. |
| `calibration` | The complete measured calibration record. |
| `producer` | The program digest independently verified by the measurement owner. |
| `calibration_release` | The independently verified release used by the producer. Its training source must match the frozen runtime. |

Before issuing the three calibration pins, the measurement owner must run the separate `transfer_qualify` verifier against its externally committed permit and four independently committed trial envelopes. Require that permit's registration, paired review and handoff to match this proposal's prior registration, review and handoff exactly. Its `decision_sha256` must equal `Pins.handoff`. Preserve the verified reservation, scratch receipts and non-overlapping times with that owner. Use the resulting `calibration_sha256`, `aggregate.producer_sha256` and `aggregate.release_sha256` for `Pins.calibration`, `Pins.producer` and `Pins.calibration_release`, respectively. The aggregate alone does not authenticate the reservation or permit history. This library checks the paired model identities, measurement and training source independently without importing that producer.

The independent reviewer supplies a further `approved` digest for the immutable execution descriptor. A party supplying both a statement and a freshly computed digest cannot establish its own authority.

## Registration interface

```python
from transfer_training.registration import Pins, Registration, derive

# These objects and commitments come from external reviewers.
pins = Pins(**trusted_commitments)
descriptor = derive(prior_registration, transfer_packet, pins)
checked = Registration(
    prior_registration, transfer_packet, pins, externally_issued_lock, approved_digest
).verify()
arm = checked.run(registered_run_id)
```

`prior_registration` is the existing `confirmation_training.registration.Registration`. The original public release commitments, teacher ID, optimizer horizon, objectives, inventory, paired selection and source identities are replayed. The two scaled topology identities are rebuilt from the same selected catalog entries. Only model scale and the latent student's 640-wide teacher input change. Both students initialize afresh. Both retain the seed-45 permutation and separate initialization, corruption and latent streams. The original pilot or a finalist checkpoint cannot initialize a student.

The descriptor retains the old checkpoint reader's list field `approved` for schema compatibility. Its two entries carry recipes and identities only. They cannot be submitted to the generic operations controller. The independently approved digest is mandatory before a worker can use a descriptor.

The packet has exactly these top-level fields.

| Field | Contents |
|---|---|
| `protocol` | `paired-transfer-v1` |
| `intent` | The existing public comparison intent for transfer with seed 45 and scale 1b. The public protocol and execution descriptor have separate commitments. |
| `handoff` | The prior 200M decision. It must reference the confirmed selection and the derived scaled variants. |
| `review` | Complete aggregate output of `confirmation.review.review` for 42, 43 and 44. |
| `audit` | Aggregate output of `claim_audit.review.review`. Fixture mode, absent serving counters, missing distant measurements and inconsistent costs fail verification. |
| `calibration` | Synthetic execution measurement under the schema below. |
| `release` | `commit`, `manifest`, `release_sha256`. Include all frozen paired dependencies and the Python files returned by `registration.files()`. |
| `budget` | `charged_transfer_hours`, `reserve` as a fraction of billed time and `long_rates` mapping each role to four explicit eight-GPU positions/s projections in width order. |

This two-arm implementation supports the registered single-pass control as the efficient serving reference. A third independent reference would need distinct evidence and a funded path. The native dense, sparse and hybrid controls exceed 80 GiB in K/V alone at the required single-H100 batch-eight 524K shape. The verifier rejects them for this path. The paired selection stays fixed if any requirement fails.

## Synthetic measurement contract

The [calibration reader](calibration.py) checks `transfer-path-v1`. The top level contains `protocol`, `release_sha256`, `runtime_sha256`, `producer_sha256`, `world=8`, `precision="bf16"`, `backend="nccl"`, `devices` and `arms`. Device entries in rank order carry `rank`, `device`, `capability` and `total_bytes`. Both `candidate` and `control` contain `run_id`, `variant`, `config_sha256`, `teacher_sha256` and two `paths`, named `packed` and `stream`.

Use the same generated 120 updates and the registered phase-separated stochastic schedule in all four trials. Each global update covers 32 rows of 16,384 positions. Packed uses four rows per rank and policy `[1, 1024, 60]`. Streamed uses a single row at a time in four synchronized accumulation slots, segment 4,096 and group 16. A latent arm uses a synthetic frozen teacher with the same topology. Its `teacher_sha256` names the intended production teacher. No actual trained teacher or external student checkpoint belongs in a scratch trial.

Each path contains the generated `input_sha256`, a distinct scratch `checkpoint_sha256`, `rows`, `profile`, `execution` and `replay`. Use the native training metrics augmented by step, stage, trainer hours and the registered address hash. The reader recomputes `training.qualification.summarize(rows, 0)`. Restart step 2 from the scratch step-1 checkpoint. Supply `training.execution.combine` and the eight `long_training.evidence.compare` records in `replay.checks`. The remaining replay fields are `step=2`, the canonical `execution_sha256`, the per-step `input_sha256` and the same `checkpoint_sha256`. The first measured row must cover its own execution, and row 2 must include the instrumented step plus the replay duration. Each reported update time must fit inside its synchronized eight-rank clock increment. Clipped gradient sample counts, FP32 parameter and optimizer bytes, teacher bytes, operation accounting, correction safety, peak board headroom and trajectory commitments must agree. A tiny hardware smoke or an unsubstantiated success flag cannot replace this record.

## Budget and staged verification

Registration checks both arms against a 1,600 H100-hour allocation, including prior transfer charges and the declared reserve. It also checks a five-day training scenario assuming two available eight-H100 nodes. The estimated wall time excludes queue delays and time already spent on calibration. The inherited `projected_pair` diagnostics use the full phase limit. For example, `minimum_common_long_node_rate` excludes prior charges. The admission comparison adds those charges to the proposed forecast. Use actual allocation records to reconcile end-to-end consumption and time remaining.

The measured packed rate applies to 8,833 updates. The alignment at 8,834 has only 16 global rows of width 15,936. It uses the streamed 16K rate as a proxy. Starting at 65,536, the verified path uses the native single-row stream. The four explicit assumptions may be lower than the measured short stream and cannot exceed it. The runtime must remeasure each actual width. Terminal clocks reflect the real trainer ledger and exclude the separately charged 131K observer. Historical teacher preparation is recorded once, with no second debit against transfer. The student-side teacher work remains in the measured update.

`receipts.verify(paths, arm, grant, grant_digest)` reconstructs an already issued segment authorization. A future, independently reviewed worker can supply this verifier to its admission step and reuse the original update, profile, boundary and checkpoint writers. The private function bindings isolate the transfer protocol, order provider and the seed-45 crossing reviewer. No global training implementation is replaced. Use `confirmation_training.gates.layout(absolute_root, arm)` for the path structure. The original five profile stops, separate 131K observer and stage boundaries apply unchanged.

`receipts.inspect(paths, arm, grant, grant_digest)` returns the original status and measured versus assumed throughput after a completed profile. A failed stage, a clean operator pause and a measured profile remain distinct. An observed profile requires human review before continuation.

`receipts.completed(checked, absolute_root, witness, expected=witness_digest)` checks both 10B paths. The independently attested witness has the reviewed descriptor digest under `lock`, `seed=45` and both roles in `arms`. Each role has the original crossing fields `step=11778`, `sha256`, `crossing_sha256` and `release` with one release shared across `parent16`, `parent65` and `staged`. Include every authorized `grants` entry, `profiles` and `boundaries` by decimal width string and the separate `preflight_sha256`. The crossing must reproduce the logged step, position and trainer clock. Since development finishes after the worker samples its clock, the following step is also eligible when a development update first crosses the target. Every earlier grant must preserve the execution release and the approved streamed 65K policy. Retain each protected checkpoint with its original sidecar in the writing stage directory. The verifier rehashes all protected files, including steps 128 and 512, cost crossings, qualification and boundary steps, and explicit pause points. Full offline replay therefore consumes substantial storage bandwidth.

The evaluator still needs the authorized native stage histories and outcome packets. The verifier cannot supply those measurements.

## CPU verification

From the integrated checkout with the dependencies above, run the synthetic suites with one CPU thread.

```sh
export PYTHONPATH="$PWD/experiments/icml2027:$PWD/experiments/hl-block200:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest --import-mode=importlib \
    -p no:cacheprovider -q experiments/icml2027/transfer_training/tests
```

[Generated examples](tests/examples.py) illustrate record shapes and negative tests. All example identities, costs, reports and operator observations are invented to test the reader. No example establishes real confirmation success or hardware qualification. The timeline test uses 3 × 3 CPU stand-ins, miniature parameter and optimizer byte counts, simulated ranks and invented clocks. It exercises the original training writer, restart verification, separate development observer, first crossing and stage sequence for both arms.
