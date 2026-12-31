"""Single-seed 10B-position student training with a frozen training-only teacher."""

from types import SimpleNamespace

from campaign.matrix import TEACHER
from confirmation_training.binding import bind
from cycle_four import long_eval as previous, replay, train as prior
from data import check
from training import train

from . import layout
from .recipe import Recipe, VERSION, design, identity, schedule

# The new 16K targets have their own matched reference. Reuse the original
# longer-width comparison with an anchor from the very same student weights.
fresh = bind(train.evaluate_dev, development_api=layout.development_api)
references = bind(previous.references, layout=layout)
score = bind(previous.score, layout=layout, fresh=fresh, references=references)
_preflight = bind(
    prior.preflight,
    VERSION=VERSION,
    layout=layout,
    identity=identity,
    design=design,
    long_eval=SimpleNamespace(_checked=previous._checked, references=references),
)


def preflight(recipe, root, review):
    check(
        isinstance(recipe, Recipe)
        and review["seed"] == recipe.seed == 42
        and review["minimum_hours"] == schedule.MINIMUM_HOURS
        and review["target_positions"] == schedule.TARGET
        and review["teacher"] == recipe.teacher_sha256
        and review["cases"] == layout.CASES
        and review["suffixes"] == layout.SUFFIXES,
        "student or supervision mismatch",
    )
    _preflight(recipe, root, review)


def runner():
    return replay.bind_run(bind(train.run, identity=identity, score=score))


_checked = bind(
    prior.checked_run,
    VERSION=VERSION,
    layout=layout,
    preflight=preflight,
    runner=runner,
)


def checked_run(recipe, root, out, device, charge, teacher_path=None):
    check(
        teacher_path == out.parents[1] / TEACHER
        and teacher_path.resolve() == teacher_path,
        "unexpected teacher input",
    )
    return _checked(recipe, root, out, device, charge, teacher_path)


if __name__ == "__main__":
    bind(train.main, Recipe=Recipe, run=checked_run)()
