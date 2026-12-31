# Predictive-state BF16 device candidate

This opt-in module prepares an isolated numerical qualification. It installs methods on a new [state_scale](../state_scale) instance and keeps the existing CPU controls, worker, release and training recipes untouched. **Only the tiny CPU mirror has run.**

## Contract

[Candidate](./__init__.py) fixes one P1, P2, D1 or D2 student, one width and one explicit `torch.device`. Its constructor validates metadata without probing hardware or allocating a model.

| Mode | Device | Size | Positions | Segment / group / CE tile |
|---|---|---|---|---|
| `cpu_mirror` | CPU | tiny | 256 or 288 | 64 / 2 / 256 |
| `cuda_bf16` | Indexed H100, SM90, native BF16 | 200m | 131072, 262144 or 524288 | 4096 / 16 / 256 |

For example, the CPU test uses the following binding.

```python
import torch
from state_device import Candidate, row_scope

study = Candidate(arm="D2", size="tiny", width=288,
                  device=torch.device("cpu"), mode="cpu_mirror")
net = study.make()
```

For a separately authorized hardware check, the caller must initialize and select the indexed device, keep CPU FP32 defaults and use the CUDA default stream for the entire row. The adapter never changes the current device. Construct the optimizer after moving the student. Restore state dictionaries into freshly bound instances when changing width. The caller must order teacher production and all external parameter or optimizer writes on that same stream. Tensor device checks cannot prove an external producer has finished.

Use `study.inputs(bundle, begin, [index], step, study.device, recipe)`. The native AR corruption and ordered target plan run on CPU. Blocking copies move the exact row tensors and linked indicator. The linked index transfers once before segment slicing. Ordinary rows create one local device range. This preserves ordering across replay but adds host transfer work that must enter timing.

Use `with row_scope(net)` around one complete forward and first-order backward. Use BF16 autocast with `cache_enabled=False` for the forward and the original global denominator. Supply the detached teacher row, returned seeds, `segment=study.segment` and `group=study.group`. Packed rows, evaluation, side streams and alternative CE tiles remain outside the contract.

The [vocabulary edge](vocabulary.py) reuses one detached BF16 table prefix per row. Every nonempty tile has a fresh gradient path into the FP32 master. The original padding derivative casts directly into new storage and clears the tail. Autograd retains the tied embedding contributions. A genuinely empty target tile retains the original forward and omits only its table derivative.

## Verification and limits

From `experiments/icml2027` run the generated tests with one CPU thread.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
python -B -m unittest discover -s state_device/tests -v
```

The [tests](tests/test_candidate.py) compare all four students against state_scale for two updates with an in-memory checkpoint and optimizer restore. They check ordered ordinary and sparse targets, empty segments, teacher supervision, replay, exact row statistics, gradients, clipping, AdamW and operator counts. Separate checks cover fresh gradient storage, noncontiguous upstream values, signed zero, mutated indices and device guards. CUDA rejection tests use metadata and stubs.

Real H100 qualification still requires a matched native comparison including target transfers, device-specific reductions, replay and restart, gradient synchronization and actual peak memory. The inherited [activation and boundary costs](../state_speed/README.md), concurrent CE tensors, teacher and allocator may exceed available memory. No full-size allocation, CUDA kernel, collective, throughput or memory measurement has been performed here.

## Generated distributed restart

The [two-rank CPU harness](distributed.py) runs the native trajectory without interruption and checks its ordinary restart. The device candidate binds a new 288-position instance after the 256-position step. It resumes both its own checkpoint and the native checkpoint. This tests transfer at the width boundary. The candidate has no uninterrupted trajectory across widths.

From the same environment as above, run the following twice in separate empty directories for the output. Set `CHECKS` to the output directory and stay in the experiment directory.

```sh
for arm in P1 P2 D1 D2
do
  python -B -m state_device.distributed "$arm" > "$CHECKS/$arm.json" || exit 1
done
```

The driver writes two Gloo status lines followed by a JSON object for each arm. Compare the parsed objects across repetitions against [the saved results](distributed.json) by arm. For both restarts the model and AdamW state, local and synchronized gradients, and update fingerprints agreed with the native trajectory. This checks CPU data parallelism on tiny inputs. It cannot establish equivalence under CUDA or NCCL.
