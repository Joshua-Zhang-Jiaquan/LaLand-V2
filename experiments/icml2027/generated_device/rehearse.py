"""Execute the witness pipeline on the disposable two-rank CPU D2 mirror."""

if __name__ == "__main__":
    import sys
    from generated_step.local import launch

    sys.stdout.buffer.write(launch("witness"))
    raise SystemExit(0)

from confirmation_training.binding import bind
from generated_step import driver
from stream_cast.candidate import require
from .trajectory import run


def pair():
    report = run(driver.CPU)
    require(
        report["passed"] and report["exact"] and not report["instrumented"],
        "expected exact paired CPU restart witnesses",
    )
    return report


_rank = bind(driver._rank, run=pair)
