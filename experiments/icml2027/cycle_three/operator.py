"""Keep the shared lease, inventory and scheduler checks of the original operator."""

import shlex
from confirmation_training.binding import bind
from iterative import operator as original
from .campaign import Recipe, VERSION, require
from .train import preflight
from .worker import module

spec_for = bind(original.spec_for, Recipe=Recipe)
inventory = bind(original.inventory, Recipe=Recipe, VERSION=VERSION)


def command(args):
    shell, script, *rest = args
    require(shell == "bash" and script.endswith("/ops/worker.sh"), "worker")
    return shlex.join(
        [shell, script.removesuffix("ops/worker.sh") + "cycle_three/worker.sh", *rest]
    )


execute = bind(
    original.execute,
    Recipe=Recipe,
    spec_for=spec_for,
    inventory=inventory,
    command=command,
    VERSION=VERSION,
    module=module,
    preflight=preflight,
)
