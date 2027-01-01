# Reconcile the paired worker receipts

The disposable [controller](../state_controller/README.md) produces the body and a separate audit before worker teardown. The worker later adds its start, end and duration to the body. The [timing comparison](../state_measure/README.md) authenticates the clocked bodies. This check links those results to the separate replay and operator observations. Use it for both treatments in chronological order.

```python
from state_receipts import compare

result = compare(
    plan, first, second,
    pins=(plan_sha, first_sha, second_sha),
    audits=(first_audit, second_audit),
    audit_pins=(first_audit_sha, second_audit_sha),
    parent_meta=parent_identity["metadata"],
)
```

Obtain the five canonical SHA-256 values independently. Use the metadata digest from the authenticated [parent identity](../state_score/README.md). Keep the underlying records private. The shared starting checkpoint and two first-credit snapshots must all have different payload hashes. The two snapshots bind different mode labels even if all model values agree.

The verifier checks each unclocked body after removing exactly three clock fields. It reconstructs the snapshot metadata from the first credited event, checks the two probe comparisons and the instrumented replay against the actual credited scores, and recomputes operator totals and trace timing bindings. The new comparison uses the same 20 warmups and 100 measured credits as before. It returns no authorization.

The observed sample digest includes clipped gradients. A changed digest alone cannot tell whether parameters, moments or gradients changed. The maximum error alone cannot reproduce elementwise relative tolerances. Those comparisons run on the worker. End-of-update memory peaks also omit setup, checkpointing and teardown. Require separate device and billing evidence before making a performance decision.

## Generated tests

Run from `experiments/icml2027` with repository dependencies installed on one CPU thread.

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -B -m unittest discover -s state_receipts/tests -v
python -B -m unittest discover -s state_measure/tests -v
```

The two test workers use toy AdamW states, simulated ranks and synthetic operator counts. Faults include exchanged receipts, altered first-credit identity, false numerical differences and changed execution counters with recomputed outer witnesses. No GPU timings or real student measurements enter these tests.
