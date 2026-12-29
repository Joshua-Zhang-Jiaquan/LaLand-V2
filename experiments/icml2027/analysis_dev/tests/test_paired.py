import numpy as np
import pytest
from analysis_dev.paired import interval
from analysis_dev.scoring import effects, DOMAINS
from analysis_dev.synthetic import streams


def test_repeat_draws_group_by_document():
    draw = np.zeros((2, 10, 20), dtype=np.int64)
    a = np.full((2, 20, 2), 0.6)
    a[:, 0, 0] = 0.2
    assert interval(a, draw)["ci95"] == pytest.approx([0.4, 0.4])


def test_suffix_pairing():
    rows = [
        dict(
            domain=d,
            id=i,
            suffix=str(i),
            tokens=256,
            bytes=381,
            source=d,
            long={"nll": 1.0},
            short={"nll": 1.1},
        )
        for d in DOMAINS
        for i in range(64)
    ]
    paired = effects(rows, rows)
    assert paired["long_nll"]["ci95"] == [0.0, 0.0]
    with pytest.raises(ValueError, match="unpaired"):
        effects(rows, rows[::-1])


def test_synthetic_bindings():
    x, active, evidence = streams(1001)
    for row, pages, labels in zip(x, evidence, active, strict=True):
        for block, pair in enumerate(pages.tolist()):
            if pair[0] < 0:
                continue
            p = 16 * pair[0]
            q = block * 32
            assert p + 16 <= q - 32
            assert row[q - 8 : q].equal(row[p : p + 8])
            assert row[q : q + 4].equal(row[p + 8 : p + 12])
            assert labels[q : q + 4].all()


def test_rotated_bindings_are_paired_and_stay_in_the_selected_page():
    from analysis_dev.copy_probe import shifted

    x, _, pages = streams(900000)
    y, after = shifted(900000)
    assert after.equal(pages)
    for row, shifted_row, indices in zip(x, y, pages, strict=True):
        for q, (first, _) in enumerate(indices.tolist()):
            if first < 0:
                continue
            original = row[16 * first : 16 * first + 16]
            changed = shifted_row[16 * first : 16 * first + 16]
            assert any(original.roll(i).equal(changed) for i in range(1, 5))
            assert row[32 * q - 8 : 32 * q + 4].equal(shifted_row[32 * q - 8 : 32 * q + 4])
