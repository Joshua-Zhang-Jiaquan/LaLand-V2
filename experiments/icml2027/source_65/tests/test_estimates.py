import numpy as np
import pytest

from source_65 import analysis


def labels():
    return [
        d
        for d, n in zip(analysis.DOMAINS, analysis.SIZES, strict=True)
        for _ in range(n)
    ]


def test_preserve_actual_weights_and_reciprocal_clusters():
    d = labels()
    layout = analysis.checked_layout(d)
    matrix = analysis.weights(layout)
    assert matrix.shape == (10000, 55)
    np.testing.assert_allclose(matrix.sum(1), 1, rtol=0, atol=1e-13)
    np.testing.assert_allclose(matrix[:, 16:23].sum(1), 14 / 110, rtol=0, atol=1e-13)
    scores = np.full((110, 8, 2, 256), 3.0)
    scores[::2, 2, 0, :] += 1
    scores[1::2, 2, 0, :] -= 1
    effects = analysis.contrast(scores)
    stats = analysis.summarize(effects, layout, matrix)
    assert stats["live"]["all"]["gain_4"]["ci95"] == [0.0, 0.0]
    with pytest.raises(ValueError):
        analysis.checked_layout(d[::-1])


def test_effects_and_repetition():
    f1 = np.full((110, 8, 2, 256), 4.0)
    f2 = f1.copy()
    f2[:, 2, 0, :] = 3.0
    f2[:, 5, 0, :] = 5.0
    f2[:, 4, 0, :] = 2.0
    terms = analysis.comparison(analysis.contrast(f2), analysis.contrast(f1))
    assert np.all(terms["live"]["long"] == 1)
    assert np.all(terms["live"]["gain_4"] == 1)
    assert np.all(terms["live"]["identity"] == 2)
    assert np.all(terms["live"]["repair"] == 1)
    assert np.all(terms["off"]["identity"] == 0)
    flags = [[("absent", "earlier")] * 8 for _ in range(110)]
    flags[0][1] = ("earlier", "absent")
    out = analysis.repeats(terms, flags)
    assert out["earlier"]["blocks"] == 1 and out["absent"]["blocks"] == 879
    assert out["earlier"]["means"]["identity"] == 2
