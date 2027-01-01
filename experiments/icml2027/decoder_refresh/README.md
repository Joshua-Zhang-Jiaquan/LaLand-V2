# Refresh decoder projection values once per row

This opt-in D2 engine combines [decoder replay](../decoder_replay) with the
per-use cast derivative in [row projection](../row_projection). It leaves the
student, teacher, training adapter and previously measured implementations
unchanged. No hardware measurement is included.

## Contract

Use a fresh engine after the final device move, weight restore and distributed
wrap. Its public surface matches `decoder_replay.Engine` for complete rows.
The existing [row adapter](../replay_row) already calls these methods in order.
A caller can bind a private constructor for a paired experiment.

```python
from confirmation_training.binding import bind
from decoder_refresh import Engine
from replay_row import Session

class Trial(Session):
    __init__ = bind(Session.__init__, Engine=Engine)

trial = Trial(net)
# As with Session, wrap an entire update in trial.active().
# The original row scope, teacher, optimizer, autocast and DDP calls stay intact.
```

At the lower level call `engine.check()` in ordinary grad mode without
autocast before and after a row. Between checks call
`engine.initial(x, rot, bank)` once for each full segment in order, then
`engine.backward(x, rot, bank, dy)` once per segment in the caller's
backward order. Use no grad and ordinary versioned tensors. Calls accept
uncached BF16 autocast. The outer adapter owns segment matching, checkpoint
lifetimes and DDP. Use a single CPU thread, one exclusive worker and the
selected default stream under the original strict H100 policy.

Each of the 28 decoder layers keeps four private BF16 weight buffers at
stable addresses. The first initial call copies all 112 projections from
the current FP32 masters. Each fresh derivative uses its own cast edge to
convert its BF16 projection gradient to FP32. No BF16 gradient is accumulated
across segments. The mirror still exposes 197 FP32 leaves in the original
order, including normalization and attention parameters. The external DDP
edges use the student's actual parameters. Initial outputs and every input
and parameter derivative retain caller-owned storage.

Update master values only between checked rows. A changed tracked value
during a row, an interrupted row or an invalid call requires discarding the
engine. The boundary checks include module ownership and storage bindings.
Untracked writes, concurrent calls, higher derivatives, external capture
and reusing an engine after replacing parameters are unsupported. No
private buffer belongs in a checkpoint.

## Timing comparison

Compare plain replay and the trial separately using the same generated
rows, model, upstream objective, checkpoint settings and optimizer. Keep
the teacher identical. Charge preparation, three warmups and graph capture
separately. Include both refreshes, input copies, guards and returned
gradient copies in synchronized update timing. Check exact outputs, all
gradients, clipping, AdamW and restart before measuring sustained throughput.
Report peak allocated and reserved memory across ranks including setup.

For two serial 131,072-position rows the expected completed engine counts
are 2 rows, 64 initial calls, 64 derivatives and 224 projection refreshes.
Each 4,096-position segment still runs a complete decoder reconstruction
during its derivative. The [logical work model](../row_projection/traffic.py)
gives 14,336 original weight conversions and 7,168 unchanged conversion
operations for projection gradients. The 134,676,480 BF16 values occupy
256.875 MiB per worker across rows. Accounting excludes graph pools,
temporary kernels, activation memory, master storage and communication.
Refresh changes cast traffic without reducing matrix arithmetic. The
traffic difference does not establish a speedup or a peak-memory change.

## Generated CPU checks

From `experiments/icml2027` with the training dependencies available run

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../..:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s decoder_refresh/tests -v
```

The tiny CPU fixture uses four 64-position segments per row. It compares
the independent original two-mask decoder with changed upstream gradients,
counts refreshes, and checks parameter ownership and failure handling. A
separate test uses the same generated plain and linked rows as the original
row adapter, comparing two successive AdamW updates and a serialized restart.
The CPU mirror executes eagerly. Actual CUDA capture and distributed
arithmetic still need separate qualification.
