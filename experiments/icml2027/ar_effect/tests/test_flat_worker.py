"""Private packet round trips with invented losses and choices only."""

from copy import deepcopy
from types import SimpleNamespace
import sys

import pytest
import numpy as np

from loop_effect.tests.test_statistics import _generation
from ar_effect import worker as w, reproduce
from ar_effect.tests.test_decomposition import _inputs


def test_registered_sources(monkeypatch, capsys):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    pins = [w.identity(p) for p in w.PARTS]
    assert [p["checkpoint"] for p in pins] == [w.S30["checkpoint"]] * 3 + [w.S29["checkpoint"]] * 2
    assert all(p["split"] == "development" and not p["eligible_for_nomination"] for p in pins)
    assert len({w.p.digest(p) for p in pins}) == 5
    monkeypatch.setattr(sys, "argv", ["ar_effect.worker", "identity", *w.PARTS])
    w.main()
    assert capsys.readouterr().out.splitlines() == [
        k + " " + w.p.digest(v) for k, v in zip(w.PARTS, pins, strict=True)
    ]
    with pytest.raises(ValueError):
        w.identity("basegeneration")


def test_wrong_sidecar_and_checkpoint(monkeypatch, tmp_path):
    p = tmp_path / "dummy.pt"
    p.write_bytes(b"fixture")
    side = p.with_suffix(".json")
    side.write_text("{}")
    with pytest.raises(ValueError):
        w.initial_sidecar(p)
    monkeypatch.setitem(w.S30, "sidecar", w.sha(side))
    w.initial_sidecar(p)
    w.approved(p, w.S30)
    with pytest.raises(ValueError):
        w.approved(p, w.S29)
    with pytest.raises(ValueError):
        w.evaluate(None, "base4096", "single", ())


def test_restart_refuses_changed_pair_and_reuses_same_progress(monkeypatch, tmp_path):
    docs = np.zeros((2, 16384), dtype="<u4")

    def inputs(root, kind):
        for i in range(128):
            yield "text", (docs + i, i // 32, 2 * (i % 32))

    monkeypatch.setattr(w.p, "inputs", inputs)
    ck = tmp_path / "dummy.pt"
    ck.write_bytes(b"fixture")
    source = dict(kind="text", part="base4096", checkpoint=w.sha(ck))
    called = []
    monkeypatch.setattr(w, "identity", lambda part: source)
    monkeypatch.setattr(w, "approved", lambda path, src: None)
    monkeypatch.setattr(w, "load", lambda *a: None)
    monkeypatch.setattr(w, "evaluate", lambda m, k, l, t: called.append(t[2]) or 1)
    out = tmp_path / "text"
    w.p.payload(out, source)
    saved = [dict(**stamp, result=1) for stamp, _ in w.examples(None, "text")][:126]
    args = SimpleNamespace(out=out, checkpoint=ck, data=None, resume=None)
    for tag in ("suffix", "short", "source"):
        altered = deepcopy(saved)
        altered[4]["key"][tag] = "a" * 64
        args.resume = w.p.persist(out, source, altered, 140.0)
        with pytest.raises(ValueError, match="identity"):
            w.run(args, source)
        assert not called
    args.resume = w.p.persist(out, source, saved, 140.0)
    w.run(args, source)
    rows = w.restore(None, out, source, w.sha(out / "complete.json"))
    assert called == [60, 62] and len(rows) == 128
    with pytest.raises(ValueError, match="complete"):
        w.run(args, source)


def packet(tmp_path, data):
    sources, seals = {}, {}
    folders = []
    for tag, rows in data.items():
        source = w.identity(tag)
        sources[tag] = source
        root = tmp_path / tag
        folders.append(root)
        w.p.payload(root, source)
        mark = w.p.persist(root, source, rows, 100.0)
        seals[tag] = w.p.finish(root, source, mark)
    return (
        dict(sources=sources, seals=seals, results=w.analyze(data)),
        folders,
        list(seals.values()),
    )


def test_four_packet_reproduction(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    rows, ref = _inputs()
    data = {}
    for part in w.PARTS[1:]:
        length = part.removeprefix("base")
        source = ref if part.startswith("base") else rows
        result = []
        for i in range(128):
            group = [
                {k: d[k] for k in ("domain", "index", length)} for d in source[2 * i : 2 * i + 2]
            ]
            result.append(dict(unit=i, key=dict(suffix=i), label="text", result=group))
        data[part] = result
    packet_data, folders, pins = packet(tmp_path, data)
    assert reproduce.recompute(packet_data, folders, pins) == 490
    data["base4096"][9]["key"]["suffix"] = 101
    with pytest.raises(ValueError, match="mismatched paired"):
        w.analyze(data)
    packet_data["results"]["decomposition"]["short_minus_full"]["overall"]["first"]["s29"]["ci95"][
        0
    ] += 1
    with pytest.raises(ValueError):
        reproduce.recompute(packet_data, folders, pins)


def test_generation_changes(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    linked, single = _generation()
    rows = [
        dict(label="linked" if i < 32 else "single", result=q, unit=i)
        for i, q in enumerate([*linked, *single])
    ]
    for row in rows:
        q = row["result"]
        for case in q["answers"] if "answers" in q else [q["intact"], q["removed"]]:
            for hit in case["scores"].values():
                hit["first"] |= hit["exact"]
    data, folders, pins = packet(tmp_path, {"generation": rows})
    assert reproduce.recompute(data, folders, pins) == 432
    data["results"]["transitions"]["linked"]["first"]["two_minus_one"]["ties"] += 1
    with pytest.raises(ValueError, match="transition drift"):
        reproduce.recompute(data, folders, pins)
    linked[0]["answers"][0]["scores"]["one"].update(exact=1, first=0)
    with pytest.raises(ValueError, match="wrong first"):
        w.transitions(rows)
