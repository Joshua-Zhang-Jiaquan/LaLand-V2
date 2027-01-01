# Strict decoder replay on six generated D2 updates

`replay_six.witnessed(device, emit)` is an opt-in replacement for
[`stable_device.diagnose.witnessed`](../stable_device/diagnose.py) in a separately
reviewed worker. It returns the same `(report, parts)` and forwards the original
events. The caller owns admission, source and device verification, strict
settings, preflight probes, process group, isolation, limits, failure handling,
accounting, report identity and closure. Bind this package's `__init__.py`,
`replay_row` and all dependencies to the new release. Record the changed arm
definitions separately because the result schema is unchanged.

Both arms build `state_device` D2 with `candidate=True`. The three `n` updates
use its original step. The three `c` updates use a fresh `replay_row.Session`
per build. Its active scope surrounds the complete [optimizer step](../state_trial/update.py)
including both serial rows. Each arm executes steps 10,883 and 10,884 then
repeats 10,884 after a fresh model, teacher and optimizer restore. The teacher
is regenerated from its original seed.

The strict inspector still compares every rank's first unsynchronized gradient,
plus synchronized preclip and clipped gradients, weights, buffers, optimizer
moments and counters on rank zero. Its independent streamed comparisons and
all five numerical results survive, including valid failures. The same CPU
and selected-device RNG states must survive the full sequence. Every rank
must report the expected cumulative counts at construction, after each step
and again from zero on restore. The last collective checks those histories
after the original witness assembly. `per_update(kind)` and
`expected_history(kind)` expose the expected counts for `cpu` or `cuda`.

| Group | Row width | Rows per rank per integrated step | Initial | Reused | Backward |
|---|---:|---:|---:|---:|---:|
| Two CPU Gloo ranks | 256 | 2 | 8 | 8 | 8 |
| Eight H100 NCCL ranks | 131,072 | 2 | 64 | 64 | 64 |

Session construction precedes peak reset. Resident allocations count toward
the step peak. Transient setup costs can fall outside it. The original board
sample and full inventory checks run after session exit. There is no extra
model scan or collective inside a step. The instrumented trajectory carries
zero training credit and cannot support a rate or memory-fit claim.

## Local checks

From `experiments/icml2027`, the standard-library checks use in-memory fixtures
and the strict witness inspector. The smoke command additionally requires
`replay_row` and the research environment of the [pinned tiny CPU run](../generated_device/README.md#cpu-reproduction).
It starts two loopback CPU workers and prints a fingerprint only after exact
agreement. It has no hardware launcher.

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../..:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -BS -m unittest discover -s replay_six/tests -v
python -BS -m replay_six.smoke
```
