"""Re-run the generated stream_update fixture with row cast reuse on both sides."""

from types import CodeType, FunctionType

import torch
import torch.distributed as dist

from stream_cast import candidate as cast
from stream_update import cpu
from stream_update.adapter import Update

from . import candidate


def _bind(fn, **replacements):
    # Private copies keep worker modules and globals intact. In Python 3.11 some
    # replaced lookups occur in comprehension code objects inside these functions.
    names = set(fn.__code__.co_names)
    for c in fn.__code__.co_consts:
        if isinstance(c, CodeType):
            names.update(c.co_names)
    cast.require(
        fn.__globals__ is vars(cpu)
        and not fn.__closure__
        and replacements.keys() <= (vars(cpu).keys() & names),
        "expected stream_update CPU fixture",
    )
    return FunctionType(fn.__code__, {**vars(cpu), **replacements}, fn.__name__, fn.__defaults__)


def pair(case):
    _, base, teacher = cpu.pair(case)
    cls = candidate.Conventional if case == "control" else candidate.Research
    trial = cls(base.cfg)
    trial.load_state_dict(base.state_dict(), strict=True)
    return base, trial, teacher


def one_case(case, rank):
    trial = None

    def matched(kind):
        nonlocal trial
        base, trial, teacher = pair(kind)
        return base, trial, teacher

    def update(inputs, *, reuse, cpu):
        cast.require(cpu is True and type(reuse) is bool, "CPU fixture required")
        return Update(inputs, reuse=True, cpu=True)

    result = _bind(cpu.one_case, pair=matched, Update=update)(case, rank)
    count = torch.tensor(trial.witness["backward"])
    dist.all_reduce(count)
    expected = sum(row["forward_entries"] for row in result["matched_updates"])
    cast.require(int(count) == expected > 0, "missing per-projection gradients")
    return dict(result, comparison="stream_cast vs projection_grad", padded_gradients=int(count))


def rank_main(rank, root):
    _bind(cpu.rank_main, one_case=one_case)(rank, root)


if __name__ == "__main__":
    _bind(cpu.main, rank_main=rank_main)()
