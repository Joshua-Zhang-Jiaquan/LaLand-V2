"""Use generated data only. Neither real checkpoint nor a live panel is accessed."""

import json
import hashlib

import numpy as np
import pytest

from remote_endpoint import run as r, eligibility as a, STEPS, STAGES, OFFSET, geometry


def good(k):
    steps = STEPS[1 : STEPS.index(k) + 1]
    widths = (16384, 65536, 131072, 262144, 524288)
    return dict(
        arm="F2",
        chain=hashlib.sha256(str(k).encode()).hexdigest(),
        through=k,
        passed=True if steps else None,
        gates=[
            dict(
                step=n,
                width=widths[j],
                primary=True,
                passed=True,
                probe_131072=True if n in (10882, 11650) else None,
            )
            for j, n in enumerate(steps)
        ],
    )


def test_qualification_and_promotion():
    assert geometry()["intervening"] == 265984
    assert len(r.code()) == 64
    for k in STEPS:
        assert a.validated(good(k), k) == good(k)["chain"]
    for field in ("primary", "probe_131072", "passed"):
        case = good(11778)
        case["gates"][3][field] = False
        with pytest.raises(ValueError):
            a.validated(case, 11778)
    for case in (dict(through=11650), dict(arm="H2"), dict(chain=None), dict(gates=[])):
        with pytest.raises(ValueError):
            a.validated({**good(11778), **case}, 11778)


def test_boundaries():
    for s, w in STAGES.items():
        out = dict(
            step=s,
            arm="F2",
            seed=42,
            reported_gate=True,
            checkpoint="a" * 64,
            width=w,
            positions=a.boundary.positions(s),
        )
        a.boundary_checks(s, out, "a" * 64)
        for key, bad in (
            ("arm", "F1"),
            ("seed", 1),
            ("width", 65536),
            ("reported_gate", False),
            ("positions", 9),
        ):
            with pytest.raises(ValueError):
                a.boundary_checks(s, {**out, key: bad}, "a" * 64)
    with pytest.raises(ValueError):
        a.boundary_checks(11778, out, "e" * 64)


def test_reconcile_crops():
    document = (np.arange(r.LONG) % 32).astype("<u4")
    lengths = np.full(32, 2, dtype=np.int32)
    for cap in STAGES.values():
        record = dict(
            source=a.old.dev._digest(document[-cap:]),
            tokens=256,
            span=cap,
            suffix=a.old.dev._digest(document[-256:]),
            bytes=512,
        )
        a.reconcile(record, document, cap, lengths)
        for i in (-cap, -1):
            changed = document.copy()
            changed[i] += 1
            with pytest.raises(ValueError):
                a.reconcile(record, changed, cap, lengths)


def sample():
    x = np.ones((2, 18, 256), np.float32)
    x[:, 0] += 0.1
    x[:, 11] += 0.2
    x[:, 15] += 0.2
    flags = np.zeros((2, 7, 8), bool)
    flags[:, 5] = True
    ids = np.broadcast_to(np.array([OFFSET, OFFSET + 1]), (2, 3, 8, 2)).copy()
    ids[:, 2] = [OFFSET + 2, OFFSET + 1]
    x[:, 16] += 0.05
    return x, flags, ids


def test_regions_and_no_label_pages():
    _, f, ids = sample()
    r.check_pages(f, ids)
    for bad in (
        [-1, 3],
        [OFFSET - 1, 4],
        [OFFSET, OFFSET],
        [(r.LONG - r.SCORED) // 16 - 1, OFFSET],
    ):
        forgery = ids.copy()
        forgery[0, 1, 0] = bad
        with pytest.raises(ValueError):
            r.check_pages(f, forgery)
    ids[0, 1, 2] = [OFFSET - 1, OFFSET - 300]
    f[0, 0:3, 2] = True
    r.check_pages(f, ids)


def test_private_replay(monkeypatch, tmp_path):
    def attach(*args):
        return dict(generated=True), [], np.ones(40, dtype=np.float64)

    monkeypatch.setattr(r, "bind", attach)
    monkeypatch.setattr(r, "append", lambda *a: pytest.fail("replay entered model"))
    chain = hashlib.sha256()
    x, f, routes = sample()
    for i, name in enumerate(r.parent.FILES):
        o = r.prior.encode(i - 1, x, f, routes.tolist()) if i else attach()[0]
        path = tmp_path / name
        r.parent.custody.emit(path, o)
        assert r.parent.custody.consume(chain, path) == o
    result = r.run(None, None, None, None, None, tmp_path, chain.hexdigest(), True)
    assert result["results"]["linear_positive"]
    assert result["results"]["native_both_positive"]
    assert result["anchor_comparison"]["cpu_minus_gpu"] == 0
    json.dumps(result, allow_nan=False)
    with pytest.raises(ValueError):
        r.run(None, None, None, None, None, tmp_path, "c" * 64, True)
    (tmp_path / r.parent.FILES[-1]).unlink()
    with pytest.raises(ValueError):
        r.run(None, None, None, None, None, tmp_path, chain.hexdigest(), True)
