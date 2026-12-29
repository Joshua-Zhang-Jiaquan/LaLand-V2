"""Exercise real packet receipts and review on synthetic document statistics."""

from types import SimpleNamespace

import numpy as np
import pytest

from guarded_neural import intervals, worker
from shared_dev import protocol as p


def test_authenticated_restart_and_replay(tmp_path, monkeypatch):
    # Mock only the numerical workload and fixed release inputs. Reuse real
    # protocol files, row keys, digests and independent interval replay.
    selector = tmp_path / "selector"
    selector.write_bytes(b"frozen")
    prior = {"kind": "text", "route": "protected", "test": True}
    packet = tmp_path / "parent"
    p.payload(packet, prior)
    panel = [("text", (np.array([[i], [1000 + i]]), i // 32, 2 * (i % 32))) for i in range(128)]
    refs = {
        n: [dict(inactive_nll=224.0, native_nll=256.0, mixed_nll=258.0) for _ in range(2)]
        for n in intervals.LENGTHS
    }
    rows = [dict(key=p.key(label, args), label=label, result=refs) for label, args in panel]
    anchor = p.finish(packet, prior, p.persist(packet, prior, rows, 60.0))
    source = {"kind": "text", "shared_receipt": anchor, "selector": worker.sha(selector)}
    monkeypatch.setattr(p, "identity", lambda kind, route: prior)
    monkeypatch.setattr(p, "inputs", lambda root, kind: iter(panel))
    monkeypatch.setattr(worker, "identity", lambda: source)
    monkeypatch.setattr(worker.mix, "Frozen", lambda artifact: None)
    monkeypatch.setattr(worker, "load_cpu", lambda weights, data: None)
    out = tmp_path / "trial"
    args = SimpleNamespace(
        parent=packet,
        data=None,
        checkpoint=None,
        out=out,
        selector=selector,
        aggregate=tmp_path / "report.json",
    )

    with pytest.raises(ValueError, match="wrong final digest"):
        worker.reference(packet, dict(source, shared_receipt="0" * 64))

    def measurements():
        single = dict(
            active=[32.0, 34.0, 31.0, 33.0],
            inactive=224.0,
            top={name: dict(hits=1, wins=0, losses=0, changed=0) for name in intervals.ARMS},
            max_dense_error=0.0,
        )
        return dict(results=[single, single], reverts=dict(guarded=0, shuffle=1))

    visited = []

    def only_unfinished(model, reader, docs, cap, index, records):
        visited.append((index, cap))
        return measurements()

    monkeypatch.setattr(worker, "cohort", only_unfinished)
    p.payload(out, source)
    saved = [
        dict(unit=i, key=row["key"], **{n: measurements() for n in intervals.LENGTHS})
        for i, row in enumerate(rows[:126])
    ]
    args.resume = p.persist(out, source, saved, 20.0)
    saved[-1]["16384"]["results"][0]["active"][0] += 0.1
    altered = p.persist(out, source, saved, 21.0)
    with pytest.raises(ValueError, match="progress receipt"):
        worker.run(args, source)
    args.resume = altered
    with pytest.raises(ValueError, match="protected baseline"):
        worker.run(args, source)
    assert not visited
    saved[-1]["16384"] = measurements()
    args.resume = p.persist(out, source, saved, 20.0)
    worker.run(args, source)
    assert visited == [(i, n) for i in (252, 254) for n in (4096, 16384)]
    with pytest.raises(ValueError, match="complete output"):
        worker.run(args, source)
    args.complete = worker.sha(out / "complete.json")
    worker.summarize(args, source)
    report = worker.read(args.aggregate)
    assert report["receipt"] == args.complete and report["verified_intervals"] == 64
    assert report["results"]["consider_generation"] is True
    with pytest.raises(ValueError, match="new private output"):
        worker.summarize(args, source)
