# An isolated D2 vocabulary timing probe

The [registered design](DESIGN.md) fixes a comparison of the original
[device head](../state_device/vocabulary.py) with one generated-only
candidate. No job, dataset, checkpoint or distributed process is needed.
The result measures one isolated segment. It gives no training approval
or estimate of end-to-end speed.

## Run under a caller-owned guard

From `experiments/icml2027` the lightweight checks run with

```sh
python -BS -m unittest discover -s vocab_unit/tests -p test_validate.py -v
```

The full CPU tests include a small mirror with the D2 tiny dimensions and
the same 16 × 256 targets. Use the existing model environment.

```sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -m unittest discover -s vocab_unit/tests -v
```

The API for either device is

```python
from vocab_unit import run
from vocab_unit.validate import verify

report = verify(run(device))
```

Use an explicit `torch.device("cpu")` in the mirror. An independently
authorized hardware caller must set the [strict D2 policy](../stable_device/settings.py)
at startup, including the cuBLAS workspace, initialize and select one
indexed H100 and own its default stream. Use FP32 CPU defaults, one
thread, enabled gradients and no surrounding autocast. Call with an
explicit CUDA device with that same index. The diagnostic synchronizes
that device and resets its allocator peak counters. Use a disposable
worker with fresh accounting. It never calls a collective.

Keep only the aggregate and the caller's own validated software, source
and runtime receipts. Both imports above are independent of Torch.
`verify(report)` rechecks the committed design, counts, ratios, clock
arithmetic and memory bounds. It cannot establish the origin of a report.
A failed check raises and supplies no speed comparison.

## Coverage and limits

One isolated trial creates a fresh row lease and checkpoints the whole
segment using the original non-reentrant wrapper. The two linear calls,
BF16 logit tile, fresh FP32 table derivative and autograd accumulation
remain ordered. Each measured segment has 16 projections in forward,
16 replayed and 16 differentiated. Hidden inputs include 32 ignored
alignment channels whose gradient must be zero. Fresh generated inputs
are paired by seed. A synthetic log-domain mixture creates positive,
nonuniform cotangents with the ordinary global coefficient. The
untimed controls also cover signed, non-contiguous upstream values,
repeated IDs, padding, a tied embedding contribution and an AdamW
checkpoint restored into a fresh scratch arm before its second update.

The candidate uses two private FP32 workspaces. The first stages logits
and receives the native log-softmax backward result. The second starts
at positive zero and receives one negative upstream value per row,
then clears those locations after use. A new log-probability tensor and
BF16 derivative are still produced for each active tile. The idea builds
on the [earlier buffered loss](../vocab_probe/buffered.py) and never
reconstructs probabilities or changes vocabulary reduction width.
Ignore labels are excluded. Empty tiles retain the ordinary behavior.

At the 200M shape the two workspaces total 484.51 MiB. A dense FP32
loss derivative across all 16 tiles contains 3.79 GiB. The sparse buffer
instead initializes one tile and writes 8,192 scalar locations across
backward. These are logical counts. They exclude deterministic allocation
fills, effective memory traffic and implementation-specific scratch.
Any effect combines allocator, Python, scatter and kernel costs.

Four pairs warm up, including a native repeat on the first segment.
The next sixteen pairs alternate first path. `orders.native` means native
first and `orders.scratch` means scratch first. Durations are sums in
nanoseconds. Forward includes workspace creation and the BF16 table
cast. Backward includes replay and gradient accumulation. CUDA intervals
use default-stream events around those two phases. Wall time includes
final synchronization. The CPU mirror uses the host clock throughout.
`native_over_scratch` divides the summed native wall time by the summed
scratch wall time. Wins count shorter scratch wall times. No significance
or performance decision is made.

Input generation, comparison, clipping and optimizer checks lie outside
timing. The single CUDA memory record covers the whole diagnostic,
including comparisons, warmups and restart. Its board estimate adds any
positive excess of final device use over final reserve to peak reserve.
It may miss temporary external use. A real row spans many segments and
amortizes its table cast. This probe omits the reader, teacher, actual
copy path, cross-segment tied-gradient order and synchronization between
ranks. Full update parity, distributed restart and independent
measurements remain prerequisites for any proposed trainer change.
