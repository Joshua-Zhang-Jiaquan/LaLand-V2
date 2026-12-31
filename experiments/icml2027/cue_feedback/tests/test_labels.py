import numpy as np

from cue_feedback import eligibility, training


def test_visible_prefix_and_local_labels():
    doc = np.arange(16384, dtype=np.uint32)
    doc[-272:-256] = doc[160:176]
    doc[-226:-224] = doc[320:322]
    other = doc.copy()
    other[-224:] = 0
    flags = eligibility.classify([doc, other])
    assert flags[0, 0].tolist() == [True, False]
    assert flags[0, 1].tolist() == [True, True]
    np.testing.assert_array_equal(flags[0, :2], flags[1, :2])
    assert not flags[0, 2:].any()
    assert len(training.binding()["implementation"]) == 64


def test_gate_requires_both():
    for a, d, value in ((0, 1, False), (1, 0, False), (1, 1, True)):
        r = {"A_minus_W": {"mean": a}, "D_minus_W": {"ci95": [d, d + 1]}}
        assert training.gate({"effects": {"all": r}}) is value
