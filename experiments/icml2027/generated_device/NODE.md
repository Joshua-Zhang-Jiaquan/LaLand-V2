# Single-node arithmetic diagnostic

This worker implements the [six-update check](README.md). The machine-side entry point runs **one foreground torchrun** with no restarts. It has no scheduling client. It does not carry training weights forward. The authorizing controller must close all four original allocations and authenticate their terminal witnesses, reconcile all queued, running and restarting allocations and the additional QR7 group, check both project balances and reserve 30 minutes on eight H100s at priority 4. Charge the full allocation to diagnosis and assign zero optimizer credit. This uses the original allocation pool. The additional 32-card permission belongs only to QR7.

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
python -BS -m unittest discover -s generated_device/tests -p test_machine.py
python -BS -m unittest discover -s generated_device/tests -p test_verify_result.py
~~~

No output from these tests is a hardware result.
