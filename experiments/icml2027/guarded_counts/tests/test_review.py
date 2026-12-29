"""Mutation checks for the public paired evidence."""

from copy import deepcopy

import pytest

from guarded_counts import review


def test_verified_source():
    value = review.load()
    assert len(value["inventory"]["shared"]) == 10
    assert len(value["results"]) == 2


def adjust(path, replacement):
    item = deepcopy(review.load())
    parts = path.split("/")
    current = item
    for key in parts[:-1]:
        current = current[key]
    k = parts[-1]
    current[k] = replacement(current[k])
    return item


@pytest.mark.parametrize(
    "path,mutate",
    [
        ("source/eligible_for_nomination", lambda _: True),
        ("source/theta", lambda _: 0.0),
        ("inventory/shared/fit_vs_second/doc", lambda _: 1),
        ("inventory/shared/first_vs_second/hash", lambda _: 1),
        ("results", lambda d: {"first": d["first"]}),
        ("results/first/ordinary/scores/guarded/inactive", lambda s: s + 1e-5),
        ("results/second/ordinary/scores/shuffle/all", lambda s: s + 1e-5),
        ("results/first/ordinary/paired/shuffle/change", lambda s: s - 1e-4),
        ("results/first/ordinary/paired/native/interval95", lambda _: [1.0, -1.0]),
        ("results/second/ordinary/reverts/shuffle", lambda _: 98305),
        ("results/second/linked/labels", lambda n: n + 1),
        ("results/first/linked/first/vs_native/shuffle", lambda _: {"wins": 1, "losses": 1}),
        ("results/second/linked/tasks/related/scores/guarded/accepted_wrong", lambda s: s + 1),
        ("results/first/linked/all/vs_native/raw/wins", lambda s: s + 1),
        ("results/second/linked/reverts/guarded", lambda _: False),
        ("four_negative_limits", lambda x: not x),
    ],
)
def test_corrupt_evidence(path, mutate):
    with pytest.raises(ValueError):
        review.validate(adjust(path, mutate))
