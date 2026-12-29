# Offline review of H100 charges

Use [the live controller](../dispatch_guard/README.md) for current commitments, the earlier pilot allocations and admission. This separate read-only tool totals the cached terminal records while scheduler sign-in is unavailable. It cannot make a capacity decision, claim a complete project bill or reserve a card.

The [December 29 snapshot](../../../results/icml2027/qualification/billed-37.json) contains 38 attempts under the research ledger. Of those, 37 had scheduler closure receipts. S33 had an endpoint on disk and lacked a terminal scheduler record. Three earlier pilot allocations are excluded because this ledger stores no terminal bills for them.

| Phase | Closed allocations | H100-hours |
|---|---:|---:|
| Diagnosis and operator qualification | 6 | 0.6178 |
| Objective and architecture screening | 23 | 46.1578 |
| Development evaluation | 8 | 3.1333 |
| Subtotal | 37 | 49.9089 |

The total uses integer GPU-milliseconds before rounding. The sum of the displayed phase values can differ in the last digit. For each attempt, verify the manifest, release file inventory digest, spec, request, recorded job identity and allocation shape. The initial creation receipt's top-level card count can be zero. Use the one-node request and both the nested allocation and price records, which all bind the eight H100s for these runs. Multiply each terminal duration by eight once. A failure or a stop with a terminal duration still incurs a charge. Pending attempts have no inferred duration. The charge counts for S33 and the pilot must be added when their terminal records are available.

The 23 screening charges also match the corresponding published receipts, including attempt count and source. The controller remains responsible for any additional time beyond the local worker clock and for the reservations of jobs that are still open. Other projects sharing the device limit affect capacity. This report does not add their spend to the research ledger.

## Reproduce

Run the first command using an immutable copy of the ledger as it stood at measurement, including its dispatch lock file. Live state will change. The second command uses the public aggregate and synthetic records only.

```bash
export PYTHONPATH="$PWD/experiments/icml2027"
python -m expense_review.review --private "$PRIVATE" --pilot "$PILOT" \
  --reports "$PWD/results/icml2027" | cmp - results/icml2027/qualification/billed-37.json
python -m pytest -q --import-mode=importlib experiments/icml2027/expense_review/tests
```

The code takes the existing dispatch lock in shared mode, reads operator records and emits a case-free aggregate. It never calls the scheduler, inspects a checkpoint or reads data examples. A changed digest, repeated scheduler identity, malformed number or conflicting closure prevents publication.

## Can the recorded launch code be reconstructed?

**All seven historical release manifests matched.** The [independent reader](sources.py) used the committed Git objects and the public [accounting snapshot](../../../results/icml2027/qualification/billed-37.json) at [311e582](https://github.com/Joshua-Zhang-Jiaquan/LaLand-V2/commit/311e582d3e4cda74b2f7465e547d7b537b7b1825f6564e4bbcfa3a72e413ac13). Two executions produced identical [results](../../../results/icml2027/qualification/source-replay.json). No private ledger, scheduler, live worktree manifest or evaluation cases enter this replay.

| Git revision | Files in launch manifest | Recorded attempts | Reports with direct receipts | Unresolved |
|---|---:|---:|---:|---:|
| 2ba9e052 | 142 | 1 | 1 | 0 |
| 52c103ef | 63 | 3 | 3 | 0 |
| 74f58660 | 401 | 1 | 0 | 0 |
| a721636e | 114 | 17 | 16 | 1 |
| afc30942 | 24 | 4 | 4 | 0 |
| c0695876 | 35 | 6 | 6 | 0 |
| ebdcad00 | 206 | 6 | 2 | 0 |

The reader follows the exact Git tree order under both experiment roots. It includes Python, shell and JSON files outside test directories. It reconstructs every blob ID, checks its length and hashes the raw content for the launcher's two-space manifest format. This also checks that the reported commits are ancestors of the frozen snapshot. No historical code is executed.

In 32 public reports the receipt includes an attempt count, configuration hash, release hash, commit, run name and scheduler hours. Every field agreed with the recorded attempt, including all 23 completed training screens. The six other entries are two qualification tasks, the unresolved S33 attempt and the context, protected-route and eight-round scoring jobs. Their launch manifests matched. The synthetic restart report and both latent projection probes also agreed on their respective source identities. The replay cannot establish which modules a remote process actually imported, supply missing terminal receipts or prove a measured result.

Reproduce from the repository root with complete local SHA-256 Git history through the snapshot. The reader disables remote protocols and checks only this dated record even as the branch advances.

```bash
export PYTHONPATH="$PWD/experiments/icml2027"
python -S -m expense_review.sources | cmp - results/icml2027/qualification/source-replay.json
python -S -m unittest expense_review.tests.test_sources
```
