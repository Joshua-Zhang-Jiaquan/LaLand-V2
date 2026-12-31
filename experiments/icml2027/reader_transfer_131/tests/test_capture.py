from pathlib import Path
import numpy as np
import pytest
import torch
from cycle_four.model import make
from donor_65.score import read
from source_131 import observation
from reader_transfer_131 import capture as c


def pair():
    gen = torch.Generator().manual_seed(42)
    return torch.randint(0, 36, (2, 12288), generator=gen)


def test_structural_controls():
    x = np.zeros(c.SHAPE, dtype=np.float32)
    p = c.encode(1, x, np.zeros((2, 3, 8, 2), dtype=int).tolist())
    np.testing.assert_array_equal(c.decode(p, "F1", 1, p["ordered"]), x)
    for obj, i, a, reference in [
        (p, 0, "F1", p["ordered"]),
        (p, 1, "F1", "3" * 64),
        (dict(p, later=1), 1, "F1", p["ordered"]),
        (dict(p, index=True), 1, "F1", p["ordered"]),
        (p, 1, "F3", p["ordered"]),
        (dict(p, nll=""), 1, "F2", p["ordered"]),
    ]:
        with pytest.raises(ValueError):
            c.decode(obj, a, i, reference)
    x[1, 2, 1, 1, -1] = 0.1
    c.compare_single(x, "H2")
    for a in ("F1", "H1"):
        with pytest.raises(ValueError):
            c.compare_single(x, a)
    x[0, 0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        c.compare_single(x, "F2")


def test_no_later_steps_or_f2_substitution():
    for a, k in (("F2", 10882), ("F1", 11650), ("H2", 11778), ("F1", 11394.0)):
        with pytest.raises(ValueError):
            c.check_gate(Path("/absent"), a, k, "a" * 64, "b" * 64)
    with pytest.raises(ValueError):
        c.anchor_pairs(Path("/absent"), 11514)


def test_f2_matches_original_and_controls():
    torch.manual_seed(42)
    x = pair()
    m = make("F2", "tiny").eval()
    with (
        torch.inference_mode(),
        torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
    ):
        got, pages = c.score(m, "F2", x, audit=True, tail=4096)
        old, _, ref = observation.measure(m, x, audit=True, tail=4096)
    assert pages == ref
    for j, k in enumerate((0, 4, 11)):
        assert got[:, j].tobytes() == old[:, k : k + 4].tobytes()


def test_matched_geometry_and_prefix():
    x = pair()
    prior = None
    for arm in ("F1", "H1", "H2"):
        torch.manual_seed(42)
        m = make(arm, "tiny").eval()
        with (
            torch.inference_mode(),
            torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
        ):
            got, pages = c.score(m, arm, x, audit=True, tail=4096)
            if prior is None:
                prior = pages
            assert prior == pages
            if arm[1] == "1":
                np.testing.assert_array_equal(got[:, :, 0], got[:, :, 1])
            z = x[0:1].clone()
            z[0, -127:] = (z[0, -127:] + 23) % 36
            _, observed, _ = read(m, z, m.commit(z[:, :-256]))
            np.testing.assert_array_equal(
                observed[:, :129].numpy(), got[0, 1, 0, :, :129]
            )
            with pytest.raises(ValueError):
                c.score(m, "F2", x, audit=True, tail=4096)
