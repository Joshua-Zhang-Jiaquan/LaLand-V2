import pytest
from revision_transfer.clock import TOKENS, first_crossing


def contents(values):
    return [
        dict(step=j, tokens=TOKENS[j], hours=t, dev=4.5)
        for j, t in enumerate(values, 1)
    ]


def test_first_inclusive():
    assert first_crossing(contents([12.0, 23.99, 24.0, 24.1])) == dict(
        step=3, positions=TOKENS[3], previous=23.99, after=24.0
    )


@pytest.mark.parametrize(
    "values", [[24.1], [12.0, 13.0], [20.0, 17.0, 24.0], [1.0, float("nan"), 25.0]]
)
def test_inconclusive(values):
    with pytest.raises(ValueError):
        first_crossing(contents(values))


def test_no_evaluation():
    rows = contents([22.0, 24.0, 24.1])
    rows[1]["dev"] = None
    with pytest.raises(ValueError):
        first_crossing(rows)
