# Offline staging for the predictive student

`from state_mount import shared, command` exposes the two mount operations. `shared(pilot)` returns `pilot.parent / "icml2027" / "state-loop"`. `command(args)` stages one reviewed attempt and returns one quoted Bash command. It neither invokes the command nor contacts a scheduler.

The future admission controller must hold its exclusive lease, validate the campaign and previous round, check capacity, charges and deadlines, and prepare the [standard manifest](../ops/controller.py) with `iterative_review`. Pass the original six strings in the order Bash, absolute frozen `ops/worker.sh` path, attempt directory, private root, pilot directory and raw manifest SHA256. Call only after committing the three input files and before writing a request. Staging changes the filesystem and is unsuitable for a preview.

## Recovering the training-only teacher

[The archive import](archive.py) handles a retired control store whose closed training records already exist in the current store. It requires an active hold on standalone testing, an unpaused destination, a paused source and the same dispatch lock on both paths. Under that exclusive lease it compares the six original allocation files byte for byte. It verifies the pinned step-128 teacher, its receipt and the tokenizer, then atomically installs only that pair. An inconsistent destination stops the operation. It never removes a pause, copies an entire run or stages a worker request.

On December 31 the import verified all six records on the actual two stores. The destination now contains the 2,395,882,559-byte checkpoint and 1,747-byte receipt. Both SHA-256 digests match the [teacher record](../../../results/icml2027/screens/teacher-clock.json). The trainer also loaded all 199,635,840 frozen teacher parameters on CPU. All four student definitions matched its width and vocabulary. The real [offline recipe check](../state_loop/check.py) verified the four students, 232 documents and 40 controls from the active store. A temporary directory on the shared filesystem passed all 55 staging and import tests, including the directory rename and hard link operations. The directory was cleaned up. No GPU worker ran in this check.

## Required evidence

- The reviewed ticket lives at `locks/state-loop/<iterative_review>.json`. Its canonical JSON digest must match its name. Bind the exact commit, release, recipe, minutes and attempt. The original [student preflight](../state_loop/train.py) checks the version, source, seed, development panel, budget, training horizon and applicable restart evidence.
- Include `teacher` and `teacher_sidecar` in the ticket. These are the raw SHA256 values of the checkpoint and its JSON receipt from the [published training record](../../../results/icml2027/screens/teacher-clock.json). Only the registered teacher path and checkpoint hash belong in `manifest.inputs`. The controller's original input checker verifies the host payload, receipt identity, development origin and tokenizer package.
- The host stages only the teacher payload and receipt from that run. It syncs private files in a temporary directory, verifies both and publishes the pair by one rename. Other arms may reuse the same verified pair and frozen source. Stale or partial copies stop staging. The private results alias for a student points to its own mounted output.
- Each attempt directory is single use. A duplicate or incomplete prior attempt requires reconciliation by the controller. Resume needs a clean previous exit status in the host ledger, the reviewed cursor, the checkpoint and matching receipt. The trainer retains responsibility for checking the actual resumed tensor payload and optimizer replay.
- The worker verifies the manifest, release inventory, ticket, teacher bytes, receipt, hold and mounted pause marker before entering [state_loop.worker](../state_loop/worker.py). The private control store need not be visible on that node. A hold issued after staging must reach the worker mount. Include all verification I/O in the allocation charge.

## Limits and tests

Staging assumes one authorized writer, private owner access on both hosts, canonical paths, same-filesystem directory rename and hard links for ticket publication. The shell preserves the standard lock, telemetry and exit records. The synthetic checks cover all four launch argument lists, a second attempt with synthetic profile and panel checks, mutation after staging, interrupted copying and rejected duplicates. The storage checks cover the host view. The worker identity, device behavior, scheduler admission and training measurements still require a separate review.

Run from `experiments/icml2027` on one CPU thread.

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -B -m pytest -q --import-mode=importlib -p no:cacheprovider state_mount/tests
bash -n state_mount/worker.sh
```
