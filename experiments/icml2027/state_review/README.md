# Reviewing a predictive state training attempt

[Four recipes](../state_loop/README.md) · [Worker storage](../state_mount/README.md) · [Restart audit](../state_trace/README.md) · [All-width profiles](../state_profiles/README.md)

The host review constructs one attempt in memory. It accepts only the seed-42 curriculum with the registered development panel, training-only teacher, source identity and billing project. It performs no scheduler query or write. The original four-reader comparison must have finished all four 10B-position runs with successful final decisions and at least 500 aggregate credited H100-hours. A failure to meet that condition leaves the preflight closed. A schedule change requires a separate review.

## Calling the review

From the experiment directory with the released packages on the Python module path, supply the physical private controller path and the shared pilot path as absolute `Path` objects. Use the full Git release ID. The release directory must already hold the frozen file inventory.

```python
from state_review import prepare

proposal = prepare(private, pilot, commit, arm="P1", stop=120, minutes=90)
```

The example sets a proposed time limit. It confers no capacity or funding approval. The host must separately verify that a full round remains feasible under the phase limits, obtain current available capacity and check all overlapping or pending commitments. An attempt is eight cards. The shared maximum remains 32. The next review must be repeated under the same exclusive scheduling lease before committing a request.

## What is checked

- The original teacher checkpoint, receipt and tokenizer must pass the same loader checks used for training. The new target windows must reproduce the two commitments from the [development design](../state_loop/layout.py).
- For a restart, the host and worker copies of the manifest, configuration, specification and ticket must agree. The command is independently reconstructed from the mounted worker path, attempt, pilot and manifest hash. The request and creation receipt must carry this command and the same placement. Every preceding job needs its own successful closure and worker exit.
- The latest checkpoint must pass the [strict CPU loader](../state_score/checkpoint.py), including the optimizer cursor. The review reads the complete credited update history, checks all development decisions, verifies all finished profiles and authenticates the second update of each width. Each continuation also needs a consistent restart replay. A pause at a single update cannot claim two credited updates.
- Every continuation commits to all previous evidence. The review requires increasing steps and optimizer time. It matches the current reconstruction to every earlier review, including row values, checkpoint and development receipts, replay digests, the canonical 16K anchor, and the early 131K probes. A previously passing gate with changed evidence still fails. Old payloads may be pruned. This check relies on the protected host ledger and retained receipts for those steps.
- A pause before the initial 120 updates, any incomplete attempt, a hold, or a failed development gate stops the ordinary path. The code does not attempt recovery from these events or make a training recommendation.

## Controller integration

The [student hooks](hooks.py) select the registered validator and training entry point. The generic controller's default short-screen validator and teacher module belong to earlier experiments. The hooks also check all previous student specifications, associate the reviewed ticket with the manifest and independently validate the worker command after staging. Only the host writer with the exclusive lock may call this staging operation. The hooks provide no project authorization, network client or dispatch entry point.

In the [generated request test](tests/test_binding.py), the standard controller builds each initial request. It uses synthetic availability, a temporary release, the real staging functions, and simulated scheduler replies for creation and verification. The actual teacher, billing project and GPU fleet do not enter those tests. On December 31 the separate read-only host check accepted the four recipe inventories against 168 historical job specifications. It correctly rejected opening student training while the current round was incomplete. No worker directory, ledger entry or request was created in that check.

## Tests

The generated fixtures cover all four student schedules, ten planned stops per student, two partial continuations inside a phase, the worker argument sequence and substitutions in old evidence. Generated evidence exercises the host logic. It cannot establish GPU equivalence, live admission, improvement over a baseline or unique causal attribution.

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export PYTHONTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -B -m pytest --import-mode=importlib -q -p no:cacheprovider \
 state_review/tests state_mount/tests state_trace/tests state_profiles/tests
```
