"""Reuse the foreground Gloo launcher with a stricter entry limit and a private target."""

import subprocess
import sys

from confirmation_training.binding import bind
from outer_ddp import __main__ as launch

from . import require


class Local:
    TimeoutExpired = subprocess.TimeoutExpired

    @staticmethod
    def Popen(args, **options):
        require(args[:4] == [sys.executable, "-B", "-m", "outer_ddp.worker"]
                and len(args) == 6 and options["start_new_session"], "launcher changed")
        return subprocess.Popen([*args[:3], "outer_clip.worker", *args[4:]], **options)


def run():
    starting = True

    def anonymous():
        nonlocal starting
        count = launch.anonymous()
        if starting:
            require(count < 11_700_000_000, "insufficient starting headroom")
            starting = False
        return count

    return bind(launch.run, __file__=__file__, subprocess=Local, anonymous=anonymous)()


if __name__ == "__main__":
    sys.stdout.write(run())
