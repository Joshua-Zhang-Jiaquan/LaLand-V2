# Frozen encoder component study

[Prospective design](DESIGN.md) · [Teacher replay](../teacher_replay/README.md)

Use the following functions in separately reviewed workers and their offline evidence collector.

```python
from encoder_unit import measure
from encoder_unit.validate import validate, validate_group

record = measure(device, rank)
validate(record, rank)
# After the caller authenticates the complete ordered set from the four workers
validate_group(records)
```

The GPU path requires an initialized, indexed CUDA device matching rank 0, 2, 4 or 6, the default stream, one CPU thread, normal grad mode outside autocast, strict D2 precision and no process group. The caller supplies the hardware and software envelope and enforces its timeout. Treat capture faults or asynchronous errors as fatal. The module performs no allocation requests, file writes or process communication.

The JSON record carries the teacher, row and native target fingerprints in `identity`. They use the [typed tensor digest](../stream_update/state.py) with the original state dictionary, or a single tensor keyed by `ids` or `target`. The teacher has no buffers. The first and last A,B,A fingerprints per path are in `checks`. Timed targets undergo the same exact byte comparisons outside the clocks. No raw IDs or targets are returned.

`setup` separates work outside the timed windows. `windows` retains the synchronized total milliseconds for each two-row call sequence and its allocator measurements. `counts` contains the two sessions' observed workload. For each of `native`, `cast`, `staged` and `captured`, `summary` reports `wall_ms_per_row` and `event_ms_per_row` with `mean`, `median` and `native_over_path` plus `peak_allocated_bytes` and `peak_reserved_bytes`. Each ratio uses the sum across the four balanced windows. All measurements require an authenticated source and launch context. Arithmetic validation alone cannot establish that a worker ran.

## Generated checks

From the experiment directory run the standard-library tests in a small shell.

```sh
(ulimit -v 120000 && python -BS -m unittest discover -s encoder_unit/tests -p test_validate.py -v)
```

In the configured numerical environment run the CPU mirror separately.

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../..:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s encoder_unit/tests -v
```

CPU records have no hardware timings or capture evidence. No measurement or training decision is included here.
