import pytest

from shared_text.reader_restart import recover
from shared_text.restart import NAMES, read_prefix


def test_paired_restart(tmp_path, capsys):
    subset = [(dict(index=i), [i]) for i in range(16)]

    def cut(seq):
        if seq == [6]:
            raise RuntimeError("interrupted CPU")
        return 1.0, 1.1

    meta = dict(reader="synthetic")
    with pytest.raises(RuntimeError, match="interrupted"):
        recover(tmp_path, meta, subset, cut, None)
    saved = capsys.readouterr().err.strip().split("receipt=")[-1]
    prefix, _ = read_prefix(tmp_path, saved)
    assert len(prefix) == 7
    with pytest.raises(ValueError):
        recover(tmp_path, meta, subset, None, saved)
    with pytest.raises(ValueError):
        recover(tmp_path, dict(reader="different"), subset, cut, saved)
    with pytest.raises(ValueError):
        recover(tmp_path, meta, subset, cut, "0" * 64)
    seen = []

    def resume(seq):
        seen.extend(seq)
        return 2.0, 2.1

    rows, pin = recover(tmp_path, meta, subset, resume, saved)
    assert seen == list(range(6, 16))
    assert [row["head_off_nll"] for _, row in rows] == [1.1] * 6 + [2.1] * 10
    assert recover(tmp_path, meta, subset, None, pin) == (rows, pin)
    with pytest.raises(ValueError):
        recover(tmp_path, meta, subset[::-1], None, pin)
    (tmp_path / NAMES[2]).unlink()
    with pytest.raises(ValueError):
        recover(tmp_path, meta, subset, None, pin)
