"""Six strict generated D2 updates with a decoder session on the second path only."""

import os
from types import CodeType

from stable_device.entry import WORKSPACE, bind, require

__all__ = ["witnessed", "per_update", "expected_history"]


def per_update(kind):
    """Expected calls on a single rank for one complete integrated update."""
    require(kind in ("cuda", "cpu"), "unknown replay device")
    n = 64 if kind == "cuda" else 8
    return dict(rows=2, initial=n, reused=n, backward=n)


def expected_history(kind):
    """Initial and completed cumulative counts on the fresh and restored sessions."""
    calls = per_update(kind)
    return [[{k: n * v for k, v in calls.items()} for n in group]
            for group in ((0, 1, 2), (0, 1))]


def _snapshot(session):
    counts = session.counts()
    require(type(counts) is dict and all(type(v) is int for v in counts.values()),
            "invalid replay counts")
    return counts.copy()


def _verify(kind, observations):
    expected = expected_history(kind)
    require(type(observations) is list and len(observations) == (8 if kind == "cuda" else 2),
            "incomplete replay roster")
    for obs in observations:
        require(obs["rng"] is True and obs["counts"] == expected
                and all(type(v) is int for g in obs["counts"] for c in g for v in c.values()),
                "RNG changed or decoder replay missing on a rank")


class _Path:
    """Keep only counters between machines. Each session belongs to one private machine."""

    def __init__(self, trajectory, device, session, ready):
        self.source = trajectory
        self.device = device
        self.session = session
        self.ready = ready
        self.builds = self.updates = 0
        self.history = []

    def build(self, device, candidate, directory=None):
        plan = ((False, False, 0), (False, True, 2), (True, False, 3), (True, True, 5))
        require(device == self.device and type(candidate) is bool and self.builds < len(plan)
                and (candidate, directory is not None, self.updates) == plan[self.builds],
                "unexpected D2 build or restore")
        self.builds += 1
        machine = self.source.build(device, True, directory)
        require(machine.candidate is True, "both arms require state_device")
        machine._replay_six = None
        if candidate:
            self.ready()
            machine._replay_six = self.session(machine.ddp.module)
            self.history.append([_snapshot(machine._replay_six)])
        return machine

    def update(self, machine, *args, **kwargs):
        session = machine._replay_six
        require((session is None) == (self.updates < 3), "wrong replay arm")
        self.updates += 1
        if session is None:
            return self.source._update(machine, *args, **kwargs)

        history = self.history[-1]
        called = False

        def step(ddp, opt, *pos, **kw):
            nonlocal called
            self.ready()
            require(not called and ddp is machine.ddp and opt is machine.opt
                    and _snapshot(session) == history[-1], "stale decoder or step")
            called = True
            with session.active():
                return self.source._step(ddp, opt, *pos, **kw)

        # Close the session before the original board sample and witness scan.
        result = bind(self.source._update, _step=step)(machine, *args, **kwargs)
        if result[0] is None:
            return result  # The original one() emits the memory failure and stops.
        require(called, "missing integrated step")
        self.ready()
        history.append(_snapshot(session))
        return result

    def attach(self, witnessed):
        """Retain the strict Inspector class and its original history and comparisons."""
        source = self.source

        def connect(fn, **changes):
            if fn is source._run:
                require(changes.keys() == {"Witnesses"}
                        and issubclass(changes["Witnesses"], source.Witnesses)
                        and changes["Witnesses"]._check is not source.Witnesses._check,
                        "missing independent witness inspector")
                six = bind(fn, build=self.build, **changes)
                # Only the nested one() looks up _update, using this private dictionary.
                nested = [c for c in six.__code__.co_consts
                          if type(c) is CodeType and c.co_name == "one"]
                require(len(nested) == 1 and "_update" in nested[0].co_names
                        and six.__globals__ is not fn.__globals__
                        and six.__globals__.get("_update") is source._update,
                        "changed nested update binding")
                six.__globals__["_update"] = self.update
                return six
            require(fn is source.run and changes.keys() == {"_run"}, "changed strict runner")
            return bind(fn, **changes)

        return bind(witnessed, bind=connect)


def witnessed(device, emit):
    """Run inside a caller-owned strict group. Return the unchanged report and inventories."""
    import torch
    from generated_device import trajectory
    from stable_device import diagnose, settings
    from training import train

    cuda = device.type == "cuda"
    dist = torch.distributed
    require(
        device.type in ("cpu", "cuda") and dist.is_initialized()
        and dist.get_world_size() == (8 if cuda else 2)
        and dist.get_backend() == ("nccl" if cuda else "gloo")
        and (device.index == dist.get_rank() == torch.cuda.current_device() if cuda
             else os.environ.get("CUDA_VISIBLE_DEVICES") == ""),
        "expected one isolated strict device group",
    )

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
    from replay_row import Session

    path = _Path(trajectory, device, Session, ready)
    report, parts = path.attach(diagnose.witnessed)(device, emit)
    ready()
    require((path.builds, path.updates) == (4, 6)
            and (not cuda or settings.flags(torch) == policy), "changed policy or incomplete run")
    same = all(torch.equal(a, b) for a, b in zip(before, rng(), strict=True))
    _verify(device.type, train.gather(dict(counts=path.history, rng=same)))
    return report, parts
