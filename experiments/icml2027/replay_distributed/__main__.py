"""Local foreground invocation. The existing launcher owns both worker sessions."""

import subprocess
import sys

from outer_ddp import __main__ as launch

from . import guard, require


class Local:
    TimeoutExpired = subprocess.TimeoutExpired

    @staticmethod
    def Popen(args, **opts):
        require(
            args[:4] == [sys.executable, "-B", "-m", "outer_ddp.worker"]
            and len(args) == 6
            and opts["start_new_session"],
            "unexpected worker command",
        )
        guard(launch.anonymous(), starting=True)
        return subprocess.Popen([*args[:3], "replay_distributed.worker", *args[4:]], **opts)


def run():
    guard(launch.anonymous(), starting=True)
    from confirmation_training.binding import bind

    def anonymous():
        return guard(launch.anonymous(), starting=False)

    return bind(launch.run, __file__=__file__, anonymous=anonymous, subprocess=Local)()


if __name__ == "__main__":
    sys.stdout.write(run())
