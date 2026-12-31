"""Generated histories only. Never inspect training data or start an allocation."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import struct

import pytest

from source_65.roster import Crop
from source_262 import inputs, roster


def candidate(i, length=268511):
    addr = str(i)
    return Crop(
        addr,
        "math",
        11651,
        i,
        524288,
        0,
        0,
        length,
        length,
        "doc" + addr,
        "body" + addr,
        "pre" + addr,
        "row" + addr,
        "file" + addr,
    )


def test_geometry_all_breakpoints():
    assert roster.geometry(268511) == {
        "full": 266240,
        "short": 262144,
        "exchange": 3840,
        "offsets": [0, 2, 5, 8],
    }
    for spare in [512, 513, 767, 768, 769, 1024, 2048, 4095, 4096, 8192, 20000, 262144]:
        layout = roster.geometry(262144 + spare)
        assert layout["full"] - layout["exchange"] - 256 == 262144
        assert layout["full"] + layout["offsets"][-1] * 256 <= 262144 + spare
        assert sorted(set(layout["offsets"])) == layout["offsets"]
        assert layout["offsets"][0] == 0
    for bad in [None, True, 262655, 524289]:
        with pytest.raises(ValueError):
            roster.geometry(bad)


def test_prior_exclusion():
    a, b, c = [candidate(i) for i in range(3)]
    assert not any(roster.eligibility([a, b], [c]).values())
    for key in ("row", "doc", "content", "prefix", "row_hash"):
        other = replace(b, **{key: getattr(a, key)})
        assert roster.eligibility([a, other], [c])["shared_identity"]
        assert roster.eligibility([c, other], [a])["earlier_overlap"]
    assert roster.eligibility([a, candidate(4, 262510)], [c])["length_failure"]
    with pytest.raises(ValueError):
        roster.eligibility([a], [])


def test_exact_distance_and_tail_identity():
    raw = struct.pack("<I", 123) * 268511
    raw2 = struct.pack("<I", 456) * 323835
    for j in (0, 2, 5, 8):
        a = inputs.extract(raw, 266240, j)
        b = inputs.extract(raw2, 266240, j)
        short, full, exchanged = inputs.histories(a, b)
        assert len(full) == len(exchanged) == 266240 * 4
        assert len(short) == 4 * 262144
        assert full[-4 * 262400 :] == exchanged[-4 * 262400 :]
        assert short == exchanged[-len(short) :]
        assert exchanged[: 4 * 3840] == b[: 4 * 3840] != full[: 4 * 3840]
        assert len(exchanged) // 4 - 256 - (3840 - 1) == 262145
    for bad in (-1, 9):
        with pytest.raises(ValueError):
            inputs.extract(raw, 266240, bad)


def test_member_file(tmp_path):
    c = candidate(0)
    raw = struct.pack("<I", 0) * c.width
    c = replace(c, row_hash=hashlib.sha256(raw).hexdigest())
    fp = tmp_path / "tokens.u32"
    fp.write_bytes(raw)
    d = dict(dev=None, width=c.width, count=1, positions=c.width, tokens=c.token_file)
    assert inputs.member(tmp_path, d, c) == raw[: c.length * 4]
    for other in (dict(d, dev=1), dict(d, tokens="bad"), dict(d, positions=1)):
        with pytest.raises(ValueError):
            inputs.member(tmp_path, other, c)
    fp.write_bytes(raw[:-1] + b"1")
    with pytest.raises(ValueError):
        inputs.member(tmp_path, d, c)
    raw = struct.pack("<I", 248070) + raw[4:]
    fp.write_bytes(raw)
    with pytest.raises(ValueError):
        inputs.member(tmp_path, d, replace(c, row_hash=hashlib.sha256(raw).hexdigest()))


def test_commitments():
    path = Path(roster.__file__).parent
    assert (
        hashlib.sha256((path / "DESIGN.md").read_bytes()).hexdigest() == roster.DESIGN
    )
    info = json.loads((path / "roster.json").read_bytes())
    assert (
        info["program"]
        == hashlib.sha256(Path(roster.__file__).read_bytes()).hexdigest()
    )
    assert (
        info["eligible"] and info["cross_domain"] and not info["eligible_for_selection"]
    )
    assert info["target_count"] == 2048
    assert info["windows"] == roster.geometry(min(info["source_lengths"]))
    assert (
        hashlib.sha256((path / "roster.json").read_bytes()).hexdigest() == inputs.ROSTER
    )
    confirmed = json.loads((path / "inputs.json").read_bytes())
    assert confirmed["roster"] == inputs.ROSTER
    assert (
        confirmed["code"]
        == hashlib.sha256(Path(inputs.__file__).read_bytes()).hexdigest()
    )
    assert confirmed["min_distance"] == 262145
