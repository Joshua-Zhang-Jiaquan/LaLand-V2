"""No real model, documents or private packets. Exercise input alignment and sealing."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from data import sha
from route_switch import worker as w


def test_pair_attachment_requires_same_outcomes():
    full = [
        dict(native={"first": int(i == 0)}, mixed={"first": 1}, work={}, pair=[i, i + 1])
        for i in range(16)
    ]
    clean = dict(answers=[dict(native=x["native"], mixed=x["mixed"], precision={}) for x in full])
    aligned = w.attach(clean, "linked", full)
    assert "pair" not in clean["answers"][0]
    assert aligned["answers"][1]["pair"] == [1, 2]
    changed = deepcopy(full)
    changed[7]["mixed"]["first"] = 0
    for data in (changed, full[1:], list(reversed(full))):
        with pytest.raises(ValueError):
            w.attach(clean, "linked", data)


def test_single_identity_and_work():
    unit = dict(identity={"name": "fiction"}, scores={"original": dict(first=0, precision={})})
    raw = dict(identity=unit["identity"], scores={"original": dict(first=0, work={}, pair=[1, 3])})
    checked = w.attach(unit, "single", raw)
    assert checked["scores"]["original"] == dict(first=0, precision={}, pair=[1, 3])
    for changes in (dict(identity={}), dict(scores={"removed": raw["scores"]["original"]})):
        with pytest.raises(ValueError):
            w.attach(unit, "single", dict(raw, **changes))


def test_text_row_order():
    panel = {n: [dict(i=i) for i in range(4)] for n in ("4096", "16384")}
    rows = [
        dict(
            result={n: [dict(i=i, work={}, pairs=[[i, i + 1]]) for i in (j, j + 1)] for n in panel}
        )
        for j in (0, 2)
    ]
    assert w.restore(panel, rows, "text")["16384"][3] == dict(i=3, pairs=[[3, 4]])
    with pytest.raises(ValueError):
        w.restore(panel, rows[::-1], "text")
    with pytest.raises(ValueError):
        w.restore(panel, rows[:-1], "text")


def test_live_schedule(monkeypatch):
    data = dict(linked=list(range(32)), single=list(range(40)))

    def inputs(*unused):
        for key, items in data.items():
            for index in items:
                yield key, index

    monkeypatch.setattr(w.p, "inputs", inputs)
    monkeypatch.setattr(w.p, "key", lambda x, y: (x, y))
    flags = list(range(752))
    groups = list(w.schedule(None, data, data, flags))
    assert len(groups) == 72
    assert groups[0][-1] == list(range(16)) and groups[31][-1][-1] == 511
    assert groups[32][-1] == list(range(512, 518))
    assert groups[-1][-1] == list(range(746, 752))
    for i, name, ident, idx, a, b, sub in groups:
        assert ident == (name, idx) and a == b == idx and idx == (i if i < 32 else i - 32)
    with pytest.raises(ValueError):
        list(w.schedule(None, data, data, flags[1:]))
    data["single"].pop()
    with pytest.raises(ValueError):
        list(w.schedule(None, data, data, flags))


def config(tmp):
    root = tmp.resolve()
    args = SimpleNamespace(
        kind="generation",
        action="analyze",
        out=None,
        complete=None,
        checkpoint=None,
        resume=None,
        data=root / "data",
        aggregate=root / "result",
        native=root / "native",
        protected=root / "protected",
        selector=root / "selector",
        gate_a=root / "gate_a",
        gate_b=root / "gate_b",
    )
    for path in (args.data, args.native, args.protected):
        path.mkdir()
    for path in (args.selector, args.gate_a, args.gate_b):
        path.write_bytes(b"demo")
    src = dict(selector=sha(args.selector), gate=sha(args.gate_a), checkpoint=sha(args.gate_a))
    args.expected = w.p.digest(src)
    return args, src


@pytest.mark.parametrize(
    "issue",
    ["duplicate", "wrong", "label", "alias", "receipt", "outside", "perm", "changed", "sealed"],
)
def test_permission_and_exposure(tmp_path, monkeypatch, issue):
    monkeypatch.setattr(w.fit.source, "_root", lambda x: x)
    tmp_path.chmod(0o700)
    args, source = config(tmp_path)
    assert w.preflight(args, source) == args.data
    if issue == "duplicate":
        args.aggregate.touch()
    if issue == "wrong":
        args.expected = "0" * 64
    if issue == "label":
        args.action = "run"
        args.kind = "text"
        args.out = args.aggregate
        args.aggregate = None
        args.checkpoint = args.gate_a
    if issue == "alias":
        args.native = args.protected
    if issue == "receipt":
        args.complete = "0" * 64
    if issue == "outside":
        args.aggregate = args.native / "out"
    if issue == "perm":
        tmp_path.chmod(0o755)
    if issue == "changed":
        args.gate_b.write_bytes(b"other")
    if issue == "sealed":
        args.aggregate.symlink_to("missing")
    with pytest.raises(ValueError):
        w.preflight(args, source)
