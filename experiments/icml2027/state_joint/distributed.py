"""Optional two-rank generated Gloo comparison against the registered native trajectory."""

from types import SimpleNamespace

from confirmation_training.binding import bind
from state_empty.distributed import _check
from state_speed import distributed as reference
from stream_cast.candidate import require
from . import _Student, inputs, make

_native = reference.original


class _Rows:
    """Keep the harness's dense weight check and pass the same planned row to backward."""

    def __init__(self):
        self.pending = None
        self.used = 0

    def dense(self, *args):
        require(self.pending is None, "unconsumed input plan")
        rows, linked, seeds = inputs(*args)
        self.pending = rows
        return (*rows[:3], rows[3].row.weight), linked, seeds

    def connect(self, fn, **hooks):
        if fn is _native.train.backward:
            checked = hooks["inputs"]

            def planned(*args):
                # The original harness validates the label count, rank, seeds
                # and row order on the dense tensors before opening its scope.
                dense, linked, seeds = checked(*args)
                rows, self.pending = self.pending, None
                require(
                    rows is not None
                    and all(x is y for x, y in zip(dense[:3], rows[:3], strict=True))
                    and dense[3] is rows[3].row.weight,
                    "checked row differs from planned row",
                )
                self.used += 1
                return rows, linked, seeds

            hooks["inputs"] = planned
        return bind(fn, **hooks)


def _update(machine, teacher, cfg, mode, step):
    net = machine[0].module
    if mode == "native":
        require(not hasattr(net, "witness"), "expected native student")
        return _native.update(machine, teacher, cfg, mode, step)
    require(mode == "both" and type(net) is _Student and step in (1, 2), "wrong candidate")
    bridge = _Rows()
    trainer = SimpleNamespace(**dict(vars(_native.train), inputs=bridge.dense))
    candidate = bind(_native.update, train=trainer, bind=bridge.connect)
    before = net.witness.copy()
    result = candidate(machine, teacher, cfg, mode, step)
    require(bridge.pending is None and bridge.used == 2, "missing planned rows")
    _check(net.witness - before, step, _native.dist.get_rank())
    return result


_factory = bind(reference._make, make=make)
_build = bind(reference._build, make=_factory)
_run = bind(reference._run, build=_build, update=_update)


def run(arm):
    verified = reference._compare(arm, _run(arm))
    verified["modes"]["state_joint"] = verified["modes"].pop("state_speed")
    return verified


def rank_main(rank, path, arm):
    bind(_native.rank_main, run=run)(rank, path, arm)


if __name__ == "__main__":
    bind(_native.main, rank_main=rank_main)()
