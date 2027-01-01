# Single-node arithmetic diagnostic

This worker implements the [six-update check](README.md). The machine-side entry point runs **one foreground torchrun** with no restarts. It has no scheduling client. It does not carry training weights forward. The authorizing controller must close all four original allocations and authenticate their terminal witnesses, reconcile all queued, running and restarting allocations and the additional QR7 group, check both project balances and reserve 30 minutes on eight H100s at priority 4. Charge the full allocation to diagnosis and assign zero optimizer credit. This uses the original allocation pool. The additional 32-card permission belongs only to QR7.

## Shutdown and failure receipts

The launcher allows up to 28 minutes from entry through comparison before
requesting shutdown of its own foreground torchrun. An independent POSIX
timer bounds each local rank at 28 minutes 45 seconds from the same origin.
The [optional timing study](../sustained_protocol/README.md) uses the same
margins within its 120 minutes. A board-limit failure stops further numerical
checks. Rank zero records that event before the ranks leave the group.
After each observation the writer broadcasts whether recording and
the pause check both succeeded. A failed callback stops the group.
The same check covers the final report.

Worker startup, node setup, filesystem hangs and external termination can still
prevent orderly shutdown. A missing exit record invalidates a result. The
scheduler cutoff remains independent and the true billed interval must be
checked separately. Count every charge, including partial runs and overruns.

## Inputs

Use a clean, published source snapshot in the same format as `ops.controller.freeze`. The host must verify the complete inventory from the reviewed tree. Require a new private mount at the path given by `entry.root_for(pilot)`. Its release directory is named by the full published commit. The worker has a separate, single-use attempt directory at `ledger/generated-d2-131k-s42/001` beneath that mount. It must contain only three private files on first entry.

- `spec.json` equals `entry.spec()`, including both generated input digests and three CPU rehearsal commitments.
- `review.json` binds the host's verified accounting and billing decisions, user-authorized capacity split, the source release, the trial and all four closure receipts. Only a trusted host can authenticate the underlying bills.
- `manifest.json` binds the commit, release inventory and both input files. Supply its SHA256 separately in the reviewed command.

After staging and admission, the worker command runs the matched `generated_device/entry.py` under `python -I -B -S` with three arguments, the mounted attempt, the pilot directory and the manifest digest. The host checks the entry point against the published source before running it. The worker verifies the D2 modules as well as the older shared inventory. Each rank checks the entered record and confirms that the launcher still holds the attempt lock. An exit with status zero requires all six event files and both reports. The controller must still establish their contents and numerical outcome independently. The entry point validates the mounted release under a file lock and checks that the standalone hold remains in place. Both the original training mount and the new mount must be unpaused. This task supplies no dataset path, training checkpoint, evaluation set or credential to the model code.

## Memory and disk

Every rank checks the node’s available memory and the unused allowance at each visible ancestor of its memory cgroup. On a host with multiple cgroup mounts, the guard uses process membership to identify the relevant directories. It requires at least 64 GiB available and 50 GiB free in local scratch. An ancestor hidden by all mounts or a separate quota on scratch still needs a host check. The witnesses may require about 31.4 GiB including the temporary checkpoint.

## Verification

The [rank function](rank.py) checks one H100 NCCL group, allocation settings and both input digests before using the generated trajectory. It records progress after each update and stores unrounded private observations. A memory violation stops the check. A completed numerical disagreement is retained with `passed=false`. The [offline reader](verify_result.py) rechecks the comparisons, ordered observations, paired fingerprints, memory estimates, clock coverage and thresholds. Replay it on the authenticated raw report with a strict JSON parser and compare the canonical aggregate with the mounted one. Reconcile the scheduler identity, final status and bill separately, even on failure. Raw tensor references are private and disposable. A reported zero error cannot be reconstructed from a digest alone.

Run the synthetic launcher and report tests from `experiments/icml2027` without loading a GPU framework.

~~~sh
python -BS -m unittest discover -s generated_device/tests -p test_entry.py
python -BS -m unittest discover -s generated_device/tests -p test_supervisor.py
python -BS -m unittest discover -s generated_device/tests -p test_machine.py
python -BS -m unittest discover -s generated_device/tests -p test_verify_result.py
~~~

No output from these tests is a hardware result.

## Checking a completed worker

The worker emits six progress records in fixed order, a raw report and its derived summary. The [offline verifier](bundle.py) checks the launch and exit receipts, verifies the lifetime of each rank, reconstructs the comparison set for every event and regenerates the numerical summary independently. The private receipt covers every JSON file in the worker folder, including its three input records. The text log remains private and is outside the digest. Retain the digest separately from the folder. Use the original manifest digest from the host.

~~~sh
python -BS -m unittest discover -s generated_device/tests -p test_bundle.py
python -BS -m generated_device.bundle --work "$WORK" --manifest "$MANIFEST"
python -BS -m generated_device.bundle --work "$WORK" --manifest "$MANIFEST" --receipt "$RECEIPT"
~~~

On the first pass the command returns a digest only. The second pass accepts that digest and returns the regenerated aggregate. An authentic report can record a failed numerical comparison after successful execution. Check the aggregate's `passed` field separately. A failed process or a disagreement between the worker and the verifier requires retaining the private evidence and reviewing the failure. In every case include the actual device time in the diagnosis budget. The local tests cover fabricated examples and confer no hardware result.

## Admission and replay safeguards

Use `entry.record` for each of the three input files, including the final newline. The launcher rejects even rehashed JSON with a different encoding because the offline replay requires the same bytes. The worker clears conflicting CUDA allocator settings, verifies the native allocator, rejects partitioned devices and checks the full H100 memory range before NCCL startup. The report reader repeats the device and capacity checks.

The peak allocated and current reserved measurements must each cover at least 5,947,402,312 bytes on every rank. The [ordinary FP32 floor](../state_measure/__init__.py) includes the live gradient. The diagnostic additionally retains two independent copies of the 200,527,043 FP32 gradients and two 131,072 × 640 teacher outputs of at least two bytes per element. Buffers, inputs, intermediate activations and allocator slack can raise the actual peak.

The [capacity check](allocation.py) accepts four authenticated final reader receipts and the four separately identified QR7 reservations. It requires all original readers to have finished and rejects an unknown active peer, any additional synthetic attempt or an unexplained difference between the project and campaign inventories. A queued or restarting device check counts as eight cards. A completed job cannot be proposed a second time. The caller must still verify identities, bills and locks against the live service. The local tests use constructed records.

The [release builder](release.py) reads the reviewed SHA256 commit and tree with replacement objects disabled. It checks each Git blob and writes only the registered source and JSON files. It verifies the full inventory in a private staging directory. It does not use the working copy or contact the scheduler. Compare a first local build with a second build under a new private directory by passing the first inventory digest as `expected`. Use the same digest for the mounted release. Independently confirm the commit and tree on the designated GitHub branch first.
