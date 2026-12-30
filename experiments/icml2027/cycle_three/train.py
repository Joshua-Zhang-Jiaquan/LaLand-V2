"""Run the final development layout with the same DDP controls and restart schedule."""

from confirmation_training.binding import bind
from cycle_two import train as previous
from training import train
from . import layout
from .campaign import VERSION, Recipe, ROSTER, identity

preflight = bind(
    previous.preflight, VERSION=VERSION, identity=identity, layout=layout, ROSTER=ROSTER
)
runner = bind(previous.runner, layout=layout, identity=identity)
checked_run = bind(
    previous.checked_run, VERSION=VERSION, layout=layout, preflight=preflight, runner=runner
)

if __name__ == "__main__":
    bind(train.main, Recipe=Recipe, run=checked_run)()
