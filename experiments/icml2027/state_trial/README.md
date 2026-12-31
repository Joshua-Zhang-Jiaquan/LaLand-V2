# Paired predictive student updates

`Trial` connects [state_observe](../state_observe/README.md) to the [state_measure](../state_measure/README.md) contract. It has no launcher, file access, checkpoint writer, receipt signer, admission route or training credit. All generated checks run on CPU. A separate reviewed worker would still have to authenticate, allocate, run and seal each disposable treatment.

## Caller contract

Prepare the schedule and external plan witness before either treatment, following state_observe. Each slot uses a fresh process group, student, optimizer, frozen teacher and clock. Both slots use the same witnessed parent, teacher, inputs, eight devices and fixed training configuration. Bind the external observed identity to the loaded objects and release, including the teacher receipt and software. Use `state_measure.digest(recipe.fixed())` and `state_measure.digest(asdict(student.cfg))` for the two configuration fingerprints. Preserve seed 42, the allocator limit, CPU defaults and the local CUDA default stream. The caller owns those settings, the device binding and the actual costs.

Start `clock = state_observe.Clock()` at worker entry. Select the registered P1, P2, D1 or D2 recipe with its stop exactly 120 updates after the previous width. Build the native student or the matching [state_device candidate](../state_device/README.md) according to `plan["order"][slot]`. Use the original teacher loader, `training.train.Targets`, `training.train.optimizer(student, True)` and the [fixed DDP layout](../cycle_two/replay.py) on the default NCCL group. After setup, all ranks call the same methods in order.

```python
trial = Trial(
    plan, plan_pin=plan_pin, slot=slot, identity=observed_identity,
    schedule=schedule, releases=verified_releases, clock=clock,
    net=ddp, opt=opt, recipe=recipe, extra=targets,
)
```

One update has the original signature. Supply the actual reviewed bundle, absolute step and packet offset. Set both group learning rates from the full 10B schedule **after** each required load observation and before each update.

```python
for group in opt.param_groups:
    group["lr"] = recipe.lr(step, cumulative_positions)
metrics = trial(ddp, opt, bundle, begin, width, 16, step, device, recipe, targets, trace)
```

| External action in each mode | Required observation or update |
|---|---|
| Restore the authenticated parent | `trial.loaded(actual_sha256)` before changing restored groups |
| Probe offsets 1 and 2 | Two ordinary calls with `trace=None` |
| Restore the authenticated parent again | `trial.loaded(actual_sha256)` |
| Credit offset 1 in this disposable comparison | One ordinary call |
| Save that first credit and verify the new file | `trial.saved(actual_sha256)` |
| Trace offset 2 once and discard the result | One call with a fresh `training.execution.Trace(device)` |
| Restore the saved first credit | `trial.loaded(actual_sha256)` |
| Credit offsets 2 through 120 | 119 ordinary calls |
| Check the final teacher before teardown | `body = trial.complete()` |

Retain the original [restart comparisons](../cycle_four/replay.py), sample and trace review in the external controller. Supply digests from actual verified I/O. These methods check the observed in-memory state against the required witnesses but cannot authenticate a file or prove its read. The existing trainer does not emit all these callbacks. No binding into that trainer is installed.

Retain rank zero's private body. Release the adapter, models, optimizer, group and worker resources, then add `body.update(clock.finish())`. Independently seal each complete record, accounting for transient failures and setup. Use `state_measure.compare` with the plan and both chronological receipts and their independent pins. Treat a failed trial as incomplete. The adapter invalidates the mode and clears gradients on an action failure. It cannot roll back a partially applied optimizer step. The external worker must abort all peers on failed collectives or device errors.

## What the adapter measures

A private binding of [the original backward](../training/train.py) enters each observation inside its existing synchronization context. Each of two serial calls uses the actual input adapter, a fresh teacher evaluation and the original objective with global denominators. Only the second backward synchronizes. The observer owns the candidate's per-row cast lease. The step retains the native gradient clipping and AdamW calls. Timing starts after the barrier and allocator reset, ends after the optimizer device synchronization and uses FP64 MAX across ranks. The observer reads memory before any state hashes. The record uses rank zero's elapsed clock. Input checks, allocator readings, fingerprinting and extra object collectives can affect timing and memory. Worker time includes them. No hardware rate or fit has been measured.

## Generated checks

Run from `experiments/icml2027` with the repository dependencies installed.

```sh
export PYTHONPATH="$PWD:$PWD/../hl-block200:$PWD/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -B -m unittest discover -s state_trial/tests -v
```

The tests compare the two arithmetic paths against a private copy of the original training update. They use tiny generated students, an actual frozen tiny teacher, CPU BF16 student autocast, unfused CPU AdamW and one independently calculated peer contribution. They simulate the reducer, synchronization flags, clocks and rank records. The 64-token D2 CPU trace uses [the existing tiny trace helper](../stream_outer/audit.py) to exclude only construction of the short CausalBias tensor subclass from dispatch. The 4,096-token production segments use the tiled local attention path. The complete ordering checks use explicit synthetic metadata. No CPU fixture can construct a worker trial or establish device, kernel, DDP or release equivalence.
