"""Optional CPU-only exact control over the complete warmup rotation. Caller owns Gloo."""

import os

from . import LAST, _check
from .runtime import Profile


def check_cpu():
    """Use two already initialized single-thread CPU ranks, with CUDA hidden."""
    _check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "hide GPUs for the mirror")
    from sustained_step import engine as e

    cpu = e.torch.device("cpu")
    _check(e.dist.is_initialized() and e.dist.get_backend() == "gloo"
           and e.dist.get_world_size() == 2 and e.torch.get_num_threads() == 1
           and e.torch.get_default_device() == cpu and e.torch.is_grad_enabled()
           and not e.torch.is_autocast_enabled("cpu"), "expected a two-rank CPU group")
    cfg = e.recipe.Recipe(**e.recipe.design("D2", e.LAST, e.SEED))

    def trial(update):
        rng = e.torch.get_rng_state().clone()
        machine = e.build(cpu, True)
        clock = e.Clock()
        records = []
        for count in range(1, LAST + 1):
            events = []
            result = update(machine, cpu, cfg, clock, None, count, events.append)
            expected = [] if e.dist.get_rank() else [dict(event="update", **result)]
            _check(events == expected and "breakdown" not in result, "changed progress event")
            state = e._snapshot(machine, count)
            _check(result["state"] == (state if count <= 2 else None), "wrong state witness")
            records.append((result["data"], result["metrics"], state))
        clock.finish()
        _check(e.torch.equal(rng, e.torch.get_rng_state())
               and e.teacher_hash(machine.teacher) == machine.teacher_pin, "RNG or teacher changed")
        return e.digest([machine.initial, machine.teacher_pin, records])

    profile = Profile()
    original, observed = trial(e._update), trial(profile.update)
    _check(original == observed and len(profile.samples) == 8, "instrumentation drift")
    return e.train.consensus(dict(
        backend="gloo", synthetic=True, ranks=2, width=256, steps_per_trial=LAST,
        exact=True, updates_observed=len(profile.samples), marks_per_rank_update=96,
        matched_trajectory=observed, training_credit_hours=0,
    ))
