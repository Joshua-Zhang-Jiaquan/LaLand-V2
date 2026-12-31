"""Bind the reviewed torchrun entry to the four frozen-target recipes only."""

from confirmation_training.binding import bind
from ops import worker
from .recipe import validate


def module(spec):
    validate(spec)
    return "state_loop.train"


launch = bind(worker.launch_arguments, train_module=module, validate_spec=validate)

if __name__ == "__main__":
    bind(worker.main, launch_arguments=launch)()
