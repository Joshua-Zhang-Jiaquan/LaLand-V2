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
