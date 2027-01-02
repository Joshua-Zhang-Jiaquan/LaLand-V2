"""Opt-in generated D2 comparison. Both arms retain the full combined path."""

from contextlib import contextmanager
from functools import partial
from inspect import signature
from types import SimpleNamespace

from reuse_session import Session, _require
import reuse_updates
from stable_device.entry import bind, require

from .counts import observe, verify

__all__ = ["witnessed", "run"]


def _capture(base, reuse, visits):
    """Nest inside the original capture lease and DDP context, on this update only."""
    class Clocked(base):
        @contextmanager
        def row(self, ddp, *args, **kwargs):
            with super().row(ddp, *args, **kwargs):
                net = ddp.module
                head = net._lease.counts
                with reuse(net) as clock:
                    yield
            # Keep only integer counters. Inspect after the complete timed update.
            visits.append((head, clock))

    return Clocked


def _with_clock(fn, audit, visits):
    from row_clock import reuse
    if audit:
        from generated_device.capture import Capture as base
        key = "Capture"
    else:
        from sustained_step.engine import _Rows as base
        key = "_Rows"
    require(fn.__globals__[key] is base, "unexpected row capture")
    return {key: _capture(base, reuse, visits)}


class _Session(Session):
    """The outer trial's enhanced flag now selects constant reuse only."""

    def __init__(self, machine, *, enhanced, audit, observed):
        require(type(enhanced) is bool, "invalid arm")
        self.clocked = enhanced
        self.observed = observed
        super().__init__(machine, enhanced=True, audit=audit)

    def _call(self, fn, machine, args, kwargs):
        net = machine.ddp.module
        before = net.witness.copy()
        visits = []
        if self.clocked:
            result = self._candidate(fn, machine, args, kwargs, visits)
        else:
            result = super()._call(fn, machine, args, kwargs)
        if self._audit and result[0] is None:
            return result  # Preserve the original board-limit event and hard stop.
        require(all("forward" not in vars(m) for m in (net.refiner, net.refiner.cells[0])),
                "escaped clock method")
        self.observed.append(observe(self._offset + self._completed, self.clocked,
                                     net.witness, before, visits))
        return result

    # Same checks and target binding as Session._call. The original imports _update
    # locally and requires its identity, so add the capture binding only after those
    # checks. The source test enforces this single change.
    def _candidate(self, fn, machine, args, kwargs, visits):
        from confirmation_training.binding import bind
        from generated_step.rows import FIRST, LAST
        from training import train
        from training.targets import Targets

        if self._audit:
            from generated_device.trajectory import _update
        else:
            from sustained_step.engine import _update

        _require(fn is _update and fn.__globals__["train"] is train and train.Targets is Targets,
                 "unexpected update function or target source")
        call = signature(fn).bind(machine, *args, **kwargs).arguments
        number = self._completed + self._offset
        key, wanted = ("step", FIRST + number) if self._audit else ("count", 1 + number)
        _require(call["device"] == self._device and type(call[key]) is int and call[key] == wanted
                 and number < (2 if self._audit else LAST - FIRST + 1), "wrong device or update")
        private = SimpleNamespace(Batch=train.Batch, STEPS=train.STEPS, gather=train.gather,
                                  consensus=train.consensus, Targets=self._targets)
        run = bind(fn, train=private, **_with_clock(fn, self._audit, visits))
        with self._decoder.active():
            return run(machine, *args, **kwargs)


def _execute(device, emit, limit, arithmetic):
    observed = []

    def trial(source, selected, session, ready, count):
        require(session is Session, "changed combined session")
        return reuse_updates._Trial(source, selected, partial(_Session, observed=observed),
                                    ready, count)

    result = bind(reuse_updates._execute, _Trial=trial)(device, emit, limit, arithmetic)
    # Outside every update and the cumulative timer. No counters enter reports.
    from training import train
    verify(device.type, limit, train.gather((train.dist.get_rank(), observed)))
    return result


def witnessed(device, emit):
    """Return the original strict (report, witnesses), including failures."""
    return _execute(device, emit, None, None)


def _run(device, emit, *, arithmetic=None, _limit=120):
    if device.type == "cuda":
        # Caller authenticates the complete same-release report before admission.
        pairs = arithmetic.get("comparisons") if type(arithmetic) is dict else None
        require(type(pairs) is dict and pairs.keys() == {
            "nr_vs_n2", "c1_vs_n1", "c2_vs_n2", "cr_vs_n2", "cr_vs_c2",
        } and all(type(v) is dict and v.get("passed") is True and v.get("exact") is True
                  for v in (arithmetic, *pairs.values())), "require exact D2 arithmetic")
    return bind(reuse_updates._run, _execute=_execute)(
        device, emit, arithmetic=arithmetic, _limit=_limit
    )


def run(device, emit, *, arithmetic=None):
    """Fresh 120-update candidate timing under caller-owned admission and policy."""
    return _run(device, emit, arithmetic=arithmetic)
