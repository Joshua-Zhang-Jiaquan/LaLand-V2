"""Strict paired D2 reuse diagnostic and an independently built timing trial."""

import os

from replay_six import _Path
from stable_device.entry import WORKSPACE, bind, require

__all__ = ["witnessed", "run"]


def _plan(limit):
    # Per machine: enhanced, restored, completed updates expected before close.
    if limit is None:
        return [(False, False, 2), (False, True, 1), (True, False, 2), (True, True, 1)]
    return [(True, False, limit)]


def _verify(kind, limit, observations):
    expected = _plan(limit)
    require(type(observations) is list and len(observations) == {"cuda": 8, "cpu": 2}[kind],
            "missing reuse peers")
    for item in observations:
        require(item["rng"] is True and item["sessions"] == expected
                and all(type(a) is type(b) is bool and type(n) is int
                        for a, b, n in item["sessions"]),
                "changed RNG or incomplete reuse sessions")


class _Trial(_Path):
    """Reuse only the private Inspector binding. Own at most one live session."""

    def __init__(self, source, device, session, ready, limit):
        super().__init__(source, device, session, ready)
        self.limit = limit
        self.plan = _plan(limit)
        self.active = self.identity = None

    @staticmethod
    def _identity(machine):
        require(machine.candidate is True, "both paths require state_device")
        return tuple(map(id, (machine, machine.ddp, machine.ddp.module, machine.opt,
                              machine.teacher)))

    def close(self):
        active = self.active
        self.active = self.identity = None
        if active is not None:
            active.close()

    def build(self, device, candidate, directory=None):
        require(self.active is None and device == self.device and self.builds < len(self.plan),
                "overlapping or extra machine")
        enhanced, restored, _ = self.plan[self.builds]
        require(candidate is enhanced and (directory is not None) is restored,
                "changed reuse build order")
        machine = (self.source.build(device, True, directory) if self.limit is None
                   else self.source.build(device, True))
        self.identity = self._identity(machine)
        self.ready()
        self.active = self.session(machine, enhanced=enhanced, audit=self.limit is None)
        self.active.check(0)
        self.completed = 0
        self.builds += 1
        return machine

    def update(self, machine, device, cfg, clock, observer, index, *rest):
        # The numerical driver supplies auditor, step, store, prior. The timed
        # driver supplies allocation, count, emit. Keep the original function itself.
        require(self.active is not None and self.identity == self._identity(machine)
                and device == self.device and type(index) is int, "stale reuse machine")
        enhanced, restored, total = self.plan[self.builds - 1]
        audit = self.limit is None
        expected = 10883 + int(restored) + self.completed if audit else self.completed + 1
        require(index == expected and len(rest) == (2 if audit else 1), "wrong reuse update")
        self.ready()
        result = self.active.update(self.source._update, machine, device, cfg, clock,
                                    observer, index, *rest)
        if audit and result[0] is None:
            self.close()
            return result  # Preserve one()'s own memory event and hard stop.
        self.ready()
        require(self.identity == self._identity(machine), "machine changed during update")
        self.completed += 1
        self.updates += 1
        self.active.check(self.completed)
        if self.completed == total:
            self.close()  # Before the original worker deletes this machine.
            self.history.append((enhanced, restored, self.completed))
        return result

    def execute(self, emit, *, inspector=None, arithmetic=None):
        try:
            if self.limit is None:
                require(inspector is not None and arithmetic is None, "expected strict Inspector")
                result = self.attach(inspector)(self.device, emit)
            else:
                require(inspector is None, "no numerical inventory in timing")
                timed = bind(self.source.execute, build=self.build, _update=self.update)
                result = timed(self.device, emit, arithmetic=arithmetic, _limit=self.limit)
            require(self.history == self.plan and self.active is None
                    and self.updates == sum(row[2] for row in self.plan),
                    "incomplete reuse updates")
            return result
        finally:
            self.close()


def _execute(device, emit, limit, arithmetic):
    import torch
    from stable_device import settings
    from training import train

    cuda = device.type == "cuda"
    dist = torch.distributed
    require(callable(emit) and device.type in ("cpu", "cuda") and dist.is_initialized()
            and dist.get_world_size() == (8 if cuda else 2)
            and dist.get_backend() == ("nccl" if cuda else "gloo")
            and (device.index == dist.get_rank() == torch.cuda.current_device() if cuda
                 else os.environ.get("CUDA_VISIBLE_DEVICES") == ""),
            "expected one isolated strict device group")

    def ready():
        require(torch.is_grad_enabled() and not torch.is_autocast_enabled(device.type)
                and torch.get_default_dtype() == torch.float32
                and torch.are_deterministic_algorithms_enabled()
                and not torch.is_deterministic_algorithms_warn_only_enabled()
                and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == WORKSPACE,
                "require strict policy and grad mode outside autocast")

    def rng():
        states = [torch.random.get_rng_state().clone()]
        if cuda:
            states.append(torch.cuda.get_rng_state(device).clone())
        return states

    ready()
    policy = settings.flags(torch) if cuda else None
    before = rng()
    from reuse_session import Session

    if limit is None:
        from generated_device import trajectory
        from stable_device import diagnose
        trial = _Trial(trajectory, device, Session, ready, None)
        result = trial.execute(emit, inspector=diagnose.witnessed)
    else:
        from sustained_step import engine
        trial = _Trial(engine, device, Session, ready, limit)
        result = trial.execute(emit, arithmetic=arithmetic)
    ready()
    require(not cuda or settings.flags(torch) == policy, "changed kernel policy")
    same = all(torch.equal(a, b) for a, b in zip(before, rng(), strict=True))
    _verify(device.type, limit, train.gather(dict(sessions=trial.history, rng=same)))
    return result


def witnessed(device, emit):
    """Return the unmodified numerical report and independent witness inventories."""
    return _execute(device, emit, None, None)


def _run(device, emit, *, arithmetic=None, _limit=120):
    require(type(_limit) is int and (
        (device.type == "cpu" and _limit in (2, 120) and arithmetic is None)
        or (device.type == "cuda" and _limit == 120 and type(arithmetic) is dict
            and arithmetic.get("passed") is True)), "expected a preverified trial or CPU mirror")
    return _execute(device, emit, _limit, arithmetic)


def run(device, emit, *, arithmetic=None):
    """Time one fresh enhanced machine under the caller's admission and policy."""
    return _run(device, emit, arithmetic=arithmetic)
