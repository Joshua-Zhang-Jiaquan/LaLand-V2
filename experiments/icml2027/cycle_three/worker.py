"""Bind the audited worker to the versioned training entry point only."""

from confirmation_training.binding import bind
from ops import worker
from .campaign import Recipe, require


def module(spec):
    recipe = Recipe(**spec["config"])
    require(spec["kind"] == "train" and recipe.id == spec["id"], "wrong worker")
    return "cycle_three.train"


if __name__ == "__main__":
    launch = bind(worker.launch_arguments, train_module=module)
    bind(worker.main, launch_arguments=launch)()
