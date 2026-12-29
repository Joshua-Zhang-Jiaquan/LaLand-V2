import pytest
from copy_calibration.ordering import Calibration


def test_collision_counts_docs_and_equal_scores():
    a = Calibration()
    for xs, values in [([1, 1, 2], [9, 9, 5]), ([1, 2, 3], [7, 1, 3]), ([1], [8])]:
        a.record([[z] for z in xs] + [[5]] * (16 - len(xs)), values + [None] * (16 - len(xs)))
    assert a.seen == 48 and a.third() == 7
    v = a.compare([[4], [1], [1], [2], [3]], [6, 7, 7, 1, 2])
    assert (
        v["documents_strictly_higher"] == 2 and v["documents_tied"] == 1 and v["monotone_exclusion"]
    )
    assert v["feature_collision_documents"] == dict(zero=1, one=1, two=1, three_or_more=2)
    assert not a.compare([[1]], [8])["monotone_exclusion"]


def test_no_sentinel_masquerades_as_negative_rank():
    a = Calibration()
    for score in [-100, -1000, None, None, -80]:
        a.record([[1]] * 16, [score] * 16)
    assert a.third() == -1000 and len(a.best) == 3
    assert not a.compare([[2]], [-500])["monotone_exclusion"]


def test_invalid_inventory():
    a = Calibration()
    with pytest.raises(ValueError):
        a.third()
    with pytest.raises(ValueError):
        a.compare([], [])
    with pytest.raises(ValueError):
        a.compare([], [2])
