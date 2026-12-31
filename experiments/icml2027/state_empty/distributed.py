"""Optional two-rank generated replay using the existing native reference and restart checks."""

from confirmation_training.binding import bind
from state_speed import distributed as reference
from stream_cast.candidate import require
from . import make


def _check(counts, step, rank):
    # The linked row is on rank one at step one and rank zero at step two.
    empty = ((0, 1), (2, 0))[step - 1][rank]
    require(
        counts["empty"] == counts["empty_replay"] == empty
        and counts["backward"] == (8, 10)[step - 1] - empty,
        "unexpected empty-tile derivative counts",
    )


def _update(machine, teacher, cfg, mode, step):
    student = machine[0].module
    candidate = mode == "both"
    require(
        hasattr(student, "witness") == candidate and step in (1, 2), "wrong generated treatment"
    )
    if candidate:
        before = student.witness.copy()
    result = reference.original.update(machine, teacher, cfg, mode, step)
    if candidate:
        _check(student.witness - before, step, reference.original.dist.get_rank())
    return result


_factory = bind(reference._make, make=make)
_build = bind(reference._build, make=_factory)
_run = bind(reference._run, build=_build, update=_update)


def run(arm):
    verified = reference._compare(arm, _run(arm))
    verified["modes"]["state_empty"] = verified["modes"].pop("state_speed")
    return verified


def rank_main(rank, path, arm):
    bind(reference.original.rank_main, run=run)(rank, path, arm)


if __name__ == "__main__":
    bind(reference.original.main, rank_main=rank_main)()
