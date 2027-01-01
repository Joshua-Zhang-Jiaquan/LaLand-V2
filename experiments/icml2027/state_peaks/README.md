# Per-rank memory outside paired updates

This opt-in diagnostic covers six operations in each [disposable mode](../state_trial/README.md). It adds a separate private record per rank and leaves the controller body, audit, and all 123 update measurements unchanged. It starts no worker or collective.

## Integration

Use a fresh process per rank and mode. The caller independently witnesses the plan, hardware, software and inputs. Start the ordinary worker clock, select the local device, then install the cap **before** initializing NCCL, building models or allocating tensors.

```python
import state_observe
import state_peaks

clock = state_observe.Clock()
torch.cuda.set_device(rank)
monitor = state_peaks.start(plan, plan_pin=plan_pin, slot=slot, rank=rank, clock=clock)
with monitor.phase("setup"):
    # Caller owns process-group initialization, model and teacher construction,
    # optimizer, Trial using this clock, and verified controller callbacks.
    trial, packet, restore, save = open_reviewed_trial(clock)
body, audit = monitor.controller(trial, packet=packet, restore=restore, save=save)
with monitor.phase("teardown"):
    del trial, packet, restore, save
    release_remaining_references_and_destroy_group()
part = monitor.finish()
if rank == 0:
    body.update(clock.finish())
```

The two setup and cleanup functions above represent caller code. Keep the device available through teardown sampling. Each rank exports its part through private host storage. Gather in rank order outside NCCL. Seal the complete mode receipt and ordered list separately. On any error abort peers and retain failure evidence separately. An error in a local memory probe can precede another rank's collective.

```python
summary = state_peaks.verify(
    plan, receipt, ordered_parts, slot=slot,
    pins=(plan_pin, receipt_pin, ordered_parts_pin),
)
```

Pins are independently witnessed canonical `state_measure.digest` values. Repeat for the other slot and separately run [state_measure.compare](../state_measure/README.md). Verification checks the complete update receipt, rank and device identities, controller body digest, event counts, rank-zero clock linkage and all 48 phase observations. It grants no approval or training credit.

## Scope and limits

The native allocator must show zero current, peak, allocated and freed bytes at entry. The requested fraction is 0.947. Readback can equal the request or its whole-byte truncation divided by capacity. Prior counter resets and external allocations cannot be excluded by these checks.

Private copies of the [controller](../state_controller/__init__.py) bracket both parent restores, first-credit save and snapshot restore after 0, 2, 3 and 4 update events. All ranks bracket the save, including the seven nonwriters. Each phase synchronizes its local device, resets peaks while the clock is idle and synchronizes again before sampling. The existing update timer owns its own resets. Extra synchronization contributes to worker time. Post-update hashes, replay checks and other unbracketed gaps may still hide allocations.

The [ordinary estimator](../state_measure/__init__.py) uses peak reserved bytes plus positive end-of-phase board usage above current reserve. The full model residency floor is zero for these lifecycle samples because construction and release can leave empty state. The diagnostic also checks both observed endpoints against the strict 96.8% board limit and peak reserve against the 94.7% cap. `above_both_endpoints_bytes` is the maximum of each peak minus the larger corresponding endpoint. It measures a temporary increase in the high-water mark. External spikes and allocation churn below that mark can escape it.

Run the generated mocks from `experiments/icml2027` with `python -BS -m unittest discover -s state_peaks/tests -v`. They exercise the versioned receipt format and estimator with simulated rank callbacks. No device, real controller run, storage transport or distributed behavior has been validated.
