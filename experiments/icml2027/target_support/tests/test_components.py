import numpy as np
import pytest

from target_support import BLOCKS, DOCUMENTS, Support, support, decide, summarize


def test_no_target_in_lookups_same_page_support_and_repetition():
    x = np.arange(4096, dtype=np.int32)
    x[16:20] = x[-4:]
    x[32:36] = x[-4:]
    # One item on page one, an apparent four-token hit straddling two pages.
    x[30:32] = [777, 778]
    x[32:34] = [779, 780]
    a, b = decide(x, 256)
    assert all(p >= 16 for p in b)
    s = support(x, (1, 2), (62, 63), 256, (777, 778, 779, 780))
    assert s == Support(1, 1, 1, 0, False)
    x[32:36] = x[-4:]
    x[36:40] = [777, 778, 779, 780]
    x[63 * 16] = 777
    t = support(x, (1, 2), (62, 63), 256, (777, 778, 779, 780))
    assert t == Support(1, 2, 3, 1, True)
    target = (9, 8, 7, 6)
    assert support(x, (1, 2), (62, 63), 256, target) == Support(1, 2, 0, 0, False)
    with pytest.raises(ValueError):
        support(x, (1, 255), (62, 63), 256, target)


def test_mixture_reconstruction_rare_cells_and_uncertainty():
    item = [
        Support(1, 1, 1, 1, True),
        Support(1, 2, 0, 0, False),
        Support(0, 0, 3, 3, False),
        Support(2, 0, 2, 0, False),
    ] * 2
    scores = np.ones((BLOCKS, 3, 2))
    scores[:, 1] = 2.0
    scores[2::4, 2] = 2.0
    row = dict(
        group=[x.group for x in item], mean=scores.tolist(), first=scores.tolist()
    )
    rows = [row] * DOCUMENTS
    data = summarize([item] * DOCUMENTS, [rows, rows])["first"]
    assert data["all"]["effects"]["F1_address"]["conditional"] == pytest.approx(-0.75)
    assert data["all_one_neither"]["effects"]["F1_address"]["ci95"] == pytest.approx(
        [-1, -1]
    )
    assert data["all_one_neither"]["effects"]["extra_address"]["ci95"] == pytest.approx(
        [0, 0]
    )
    assert data["all_four_cropped_only"]["effects"]["F2_context"]["conditional"] is None
    assert data["all_four_cropped_only"]["effects"]["F2_context"]["ci95"] is None
    bad = dict(row, group=[0] * 8)
    with pytest.raises(ValueError):
        summarize([item] * DOCUMENTS, [rows, [bad] * DOCUMENTS])
