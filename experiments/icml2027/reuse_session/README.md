# Generated D2 teacher and decoder session

This adapter compares two generated 131K paths on the same student. It owns
one machine between construction and release. It provides no worker,
allocation decision, training credit or hardware result.

| Path | Decoder | Teacher |
|---|---|---|
| `enhanced=False` | [Original replay](../decoder_replay/) | Native frozen targets |
| `enhanced=True` on CUDA | [Projection refresh](../decoder_refresh/) | [Captured encoder](../teacher_replay/) |

Both use [the same row replay](../replay_row/) and a generated D2 machine
built with `candidate=True`. A private decoder constructor selects the
engine. A private copy of the original update selects the row target
provider. The original step still owns input generation, the two serial
rows, no-sync and synchronization boundaries, global loss denominators,
checkpoint replay, clipping, AdamW, clocks, memory samples and warmup
sections. Evidence labels stay disabled. No module global is replaced.

## Caller contract

Construct after loading the model and optimizer and wrapping in DDP.
Use one session on the owner thread and default stream. Pass the original
`generated_device.trajectory._update` with `audit=True` for the numerical
comparison or `sustained_step.engine._update` with `audit=False` for timing.
The update signature and return are unchanged.

```python
from reuse_session import Session

s = Session(machine, enhanced=enhanced, audit=audit)
try:
    s.check(0)
    for completed, args in enumerate(local_update_arguments, start=1):
        result = s.update(original_update, machine, *args)
        if audit and result[0] is None:
            handle_memory_failure_and_stop(result[2])
            break
        counts = s.check(completed)
finally:
    s.close()
```

A restore after update one needs a new machine and session. Its local
count begins at zero and its first call repeats step 10,884. An exception
or numerical memory-limit return closes the session. Closing again is safe.
Discard failed machines. The caller retains the original failure reporting,
full trajectory witnesses, RNG and rank consensus, worker and allocation
checks. Pin `reuse_session/__init__.py` and both engines, the encoder and
their dependencies in the worker release.

## What each rank checks

Each update consumes two teacher targets in rank order. Audit mode also
compares each against an independently computed, unmodified `train.Targets`
on the same row and seeds before the student forward. The check requires
disjoint storage, identical bytes including signed zeros, the expected
dtype and shape, and finite values. This extra extraction and synchronization
change time and memory. Timing mode does one extraction per row and omits
the comparison. Setup precedes the original step peak reset. Resident graph
allocations remain present during every update.

`check(completed)` returns cumulative integer counters and checks that the
teacher, worker binding and default CPU and selected-device RNG states
survived. The expected increments per update are below.

| Counter | CPU | CUDA |
|---|---:|---:|
| `rows` and `teacher_rows` each | 2 | 2 |
| `initial`, `reused` and `backward` each | 8 | 64 |
| `audited` in audit mode | 2 | 2 |
| `refreshes` with the enhanced decoder | 32 | 224 |
| `teacher_replays` with the enhanced teacher | 0 | 62 |

Other conditional counts are zero. Each CUDA teacher row starts with one
eager 4K segment and has 31 captured continuations. At width 256, native
targets disable CPU autocast and return FP32. Both tiny paths retain that
arithmetic. The CPU tests cannot certify the captured BF16 teacher.

## Checks

Run from `experiments/icml2027`. The first suite uses the standard library.
The second also exercises real tiny generated rows on one CPU thread,
with a local rank stand-in. The caller's separate two-rank rehearsal and
eight-card numerical and timing checks are still required.

```sh
python -BS -m unittest discover -s reuse_session/tests -p test_protocol.py -v
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../..:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -B -m unittest discover -s reuse_session/tests -v
```
