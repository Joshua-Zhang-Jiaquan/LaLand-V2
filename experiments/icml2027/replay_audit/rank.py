"""The dedicated child imports the research dependencies after CPU isolation."""

import torch

from generated_device import audit, compare, trajectory
from generated_step import driver
from stable_device import settings
from stable_device.entry import bind, require
from state_observe import teacher_hash
from training import train

from . import _adapt, _verify_counts


def _after(machine, record):
    """Check that closing replay itself preserved the observed post-update state."""
    net, expected = machine.ddp.module, record["state"]
    meta, weights, moments = audit.inventory(net, machine.opt, expected["count"])
    require(
        all(expected[k] == v for k, v in meta.items())
        and expected["weights"] == compare.fingerprint(weights)
        and expected["moments"] == compare.fingerprint(moments)
        and expected["clipped"] == compare.fingerprint(audit.gradients(net))
        and teacher_hash(machine.teacher) == machine.teacher_pin
        and net.training and not net._in_row and net._lease is None
        and machine.ddp.require_backward_grad_sync and not machine.ddp._has_rebuilt_buckets,
        "replay teardown modified a teacher, optimizer, model, gradient or row lifetime",
    )


def pair():
    from replay_row import Session

    driver._cpu()
    settings.activate(torch)
    before = torch.get_rng_state()
    run, histories = _adapt(trajectory, Session, _after)
    report = run(driver.CPU)
    _verify_counts(histories)
    require(
        torch.equal(before, torch.get_rng_state())
        and torch.are_deterministic_algorithms_enabled()
        and not torch.is_deterministic_algorithms_warn_only_enabled(),
        "RNG or deterministic policy changed",
    )
    return train.consensus(dict(report, replay_counters=histories))


_rank = bind(driver._rank, run=pair)
