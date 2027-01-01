# Generated decoder-row comparison

[Fixed design](DESIGN.md) · [Rank measurement](_study.py) · [Offline verification](validate.py)

The caller supplies one exclusive strict H100 on odd rank 1, 3, 5 or 7,
without a process group. Run once in a fresh process after device selection,
strict D2 policy activation and allocator setup. The caller checks the
hardware identity, memory cap, release, deadline and unique rank assignments.

```python
from refresh_unit import measure
from refresh_unit.validate import GPU, validate

record = validate(measure(device, rank), rank)
assert record["mode"] == GPU
```

Each paired entry contains one complete row per engine. Both clocks report
milliseconds. A graph-over-refresh ratio above one favors refresh. The
shape's input and owned output byte counts refer to one logical segment.
The payload size covers the persistent BF16 projection copies. Allocator
snapshots are process totals, including the other engine's resident pools
once both engines exist. CPU results contain only numerical checks.

From `experiments/icml2027` the first command runs the offline tests without
tensor packages. The final command also exercises both actual CPU engines.

```sh
python -BS -m unittest discover -s refresh_unit/tests -p 'test_validate.py' -v
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../..:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -B -m unittest discover -s refresh_unit/tests -v
```
