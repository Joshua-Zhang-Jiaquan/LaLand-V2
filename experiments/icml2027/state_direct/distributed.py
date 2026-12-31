"""Optional local Gloo replay with generated inputs and strict native fingerprints."""

from confirmation_training.binding import bind
from state_speed import distributed as reference
from stream_cast.candidate import require
from . import make


def _update(machine, teacher, cfg, mode, step):
    student = machine[0].module
    direct = mode == "both"
    require(hasattr(student, "witness") == direct and step in (1, 2), "wrong generated treatment")
    before = student.witness["backward"] if direct else 0
    result = reference.original.update(machine, teacher, cfg, mode, step)
    # Each rank sees two rows of four or five 64-token segments. At the
    # default tile each segment has one edge, including empty linked cuts.
    if direct:
        require(student.witness["backward"] - before == (8, 10)[step - 1], "missing derivative")
    return result


# Keep the existing native trajectory, synchronized updates and restart checks.
_factory = bind(reference._make, make=make)
_build = bind(reference._build, make=_factory)
_run = bind(reference._run, build=_build, update=_update)


def run(arm):
    verified = reference._compare(arm, _run(arm))
    verified["modes"]["state_direct"] = verified["modes"].pop("state_speed")
    return verified


def rank_main(rank, path, arm):
    bind(reference.original.rank_main, run=run)(rank, path, arm)


if __name__ == "__main__":
    bind(reference.original.main, rank_main=rank_main)()
