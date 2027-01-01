# Independent host witness for a predictive-state parent

Use `state_parent.witness` on an isolated CPU host before freezing either [paired measurement](../state_measure/README.md). It accepts P1, P2, D1 or D2 and the next width. The registered parent steps for 131072, 262144 and 524288 are 10882, 11394 and 11650 respectively.

Supply two read-only staged copies in separate private directories under the [storage contract](../state_storage/README.md). Each directory contains only the native checkpoint and its JSON sidecar. Use absolute physical paths, a trusted owner and no concurrent writers. The teacher filename is `step-000128.pt`. The Linux host needs private mappings, procfs, the training software and several GiB of available memory for a full student, optimizer, teacher and temporary tensors.

```python
from state_parent import witness

w = witness(
    parent, teacher, arm=arm, width=width, releases=releases,
    parent_identity=parent_identity, identity_pin=identity_pin,
    review=review, review_pin=review_pin, context=context,
)
initial = w["initial"]
identity = w["identity"]
```

* `parent_identity` is the second value from the independently reviewed [state_score load](../state_score/checkpoint.py). `review` is the completed [state_review inspect](../state_review/README.md) output and `context` its original context. Obtain both canonical digest pins from independent records. Supply the full training release map, including the screen. No packet payloads or development cases are read.
* The witness builds an unwrapped training student, checks the registered frozen teacher and reproduces its state hash. It verifies the deterministic nonpersistent target basis before and after the [native restore](../cycle_four/replay.py). It records the student state and both AdamW groups **before the next learning rate**. A second private mapping compares the raw tensor types, moments, counters and group settings to a fresh optimizer at the saved step.
* Retain the full result privately. `initial` goes into the plan unchanged. `identity` supplies only `spec`, `config`, `recipe`, `checkpoint`, `teacher_state` and `review`. Independently bind allocation, devices, worker release, software, sampler and order before pinning the plan. Keep `parent_identity_sha256` and `target_basis_sha256` outside the plan. This read-only check cannot authenticate its external pins or authorize a worker.

## Generated checks

From `experiments/icml2027` with project dependencies available, run

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -B -m unittest discover -s state_parent/tests -v
```

The tests compare all four tiny readers' target bases, then exercise a generated 237-tensor parent, tiny teacher, real CPU AdamW and the storage callback. They substitute test pins and geometry. No full-size checkpoint, hardware or performance qualification is implied.
