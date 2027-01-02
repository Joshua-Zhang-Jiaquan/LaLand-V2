"""Optional paired implementation timings after the registered primary study."""

from functools import lru_cache

from confirmation_training.binding import bind
import sketch_clock as clock
from sketch_clock import rows
from sketch_clock.tests.generated import fixture
import sketch_features
import sketch_projection
from sketch_trial.projection import require

from ._proof import digest, identity, order, projection_check, receipt, sources
from .report import aggregate, check_document

__all__ = ["identity", "order", "warm", "measure", "aggregate"]


def _series(i, args, packed):
    words, states, trace, original, weights = args
    guarded = sketch_projection.Transform(original.center, original.spread, original.frequency)
    series = []
    for arm, mode in order(i):
        fn = packed if arm in ("features", "both") else clock.measure
        fitted = guarded if arm in ("projection", "both") else original
        run = fn(words, states, trace, fitted, weights, mode)
        series.append(receipt(arm, run, args))
        del run
    comparison = projection_check(states, original, guarded, sketch_projection)
    return series, comparison


@lru_cache(maxsize=1)
def _ready():
    pin = sources()
    sketch_features.warm()
    forecast = bind(rows.forecast, _propose=sketch_features.propose)
    packed = bind(clock.measure, forecast=forecast)
    args = fixture()[:-1]
    expected = identity(*args)
    record = _document(0, args, expected, packed, pin)
    check_document(record, 0, expected, pin)
    return packed, pin


def warm():
    """Once per process, discard a full generated pass through all eight cells."""
    _ready()


def _document(i, args, expected, packed, pin):
    inputs = identity(*args)
    require(inputs == expected, "request differs from primary timing inputs")
    series, projection = _series(i, args, packed)
    require(identity(*args) == inputs, "inputs changed during comparison")
    item = dict(document=i, source=pin, inputs=inputs, projection=projection, series=series)
    return dict(item, sha256=digest(item))


def measure(i, words, states, trace, transform, weights, *, expected):
    """Return one complete private document receipt. Discard incomplete documents."""
    order(i)
    packed, pin = _ready()
    require(sources() == pin, "changed binding")
    item = _document(i, (words, states, trace, transform, weights), expected, packed, pin)
    check_document(item, i, expected, pin)
    return item
