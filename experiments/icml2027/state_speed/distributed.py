"""Optional two-rank generated CPU check against the published stream_state fingerprints."""

from hashlib import sha256

from confirmation_training.binding import bind
from stream_cast.candidate import require
from stream_state import distributed as original, review
from . import make

RECORD = "44bc6b9bf5f6ffc0f2dbe76cc52c677d6ed1d229fd547f31d6e564f382473c98"


def _make(arm, mode, size):
    require(size == "tiny" and mode in ("native", "both"), "generated comparison only")
    return original.make(arm, mode, size) if mode == "native" else make(arm, size)


# The original driver checks cast reuse for mode "both". Keep that internal
# spelling through the checks, then label the new treatment explicitly.
_build = bind(original.build, make=_make)
_run = bind(original.run, MODES=("native", "both"), build=_build)


def _compare(arm, result):
    require(sha256(review.FILE.read_bytes()).hexdigest() == RECORD, "changed reference")
    expected = review.verify()["students"][arm]
    modes = {k: expected["modes"][k] for k in ("native", "both")}
    require(result == dict(expected, modes=modes), "local result differs from frozen reference")
    modes = result["modes"]
    return dict(
        result,
        modes={"native": modes["native"], "state_speed": modes["both"]},
        reference_sha256=RECORD,
    )


def run(arm):
    return _compare(arm, _run(arm))


def rank_main(rank, path, arm):
    # Keep a top-level picklable entry for the existing spawn-based harness.
    bind(original.rank_main, run=run)(rank, path, arm)


if __name__ == "__main__":
    bind(original.main, rank_main=rank_main)()
