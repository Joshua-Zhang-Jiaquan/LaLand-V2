"""Generated prefixes only, with the cued API injected independently of its package."""

import json

import numpy as np
import pytest
import torch

from gate_audit import controls as audit


def _cued(x, pos, info):
    # Synthetic stand-in. Reuse the four-token lookup, then check all legal
    # eight-token intersections by tensor comparison instead of a scalar loop.
    assert x.shape == (1, pos.item(), 16)
    native, _ = audit.short_only(x, pos, info)
    query = x[0, -1].unfold(0, 8, 1)
    pages = x[0, native[0, 0], :-1].unfold(-1, 8, 1)
    remote = native < (16 * (pos.item() // 16) - 240)
    long_hit = (pages[:, :, None] == query).all(-1).any((1, 2))
    match = (long_hit & remote).any(-1)
    info.update(native_pair=native, suffix_match=info["remote_match"], long_match=match)
    info["remote_match"] = info["suffix_match"] | match
    info["redirected"] = remote.any(-1) & ~info["remote_match"]
    return native, torch.where(info["redirected"][..., None], info["local_pair"], native)


def test_offsets_and_paired_counts():
    x = np.arange(4096, dtype=np.int32)
    x[16 + 7 : 16 + 15] = x[-16:-8]
    x[32:40] = x[-16:-8]
    decision = audit._checked(x, _cued)
    r = audit._counts("math", (1, 2), decision)
    assert r["eligible_addresses"] == 2
    assert r["lexical_to_short_only_losses"] == r["short_only_to_cued_gains"] == 1
    assert r["lexical_to_short_only_changed_addresses"] == 2
    assert r["cued_both_records"] == 1 and r["lexical_to_cued_changed"] == 0
    # At offset eight a long match leaves no following token.
    y = np.arange(4096, dtype=np.int32)
    y[24:32] = y[-16:-8]
    assert audit._checked(y, _cued)[-1] == 0
    y[16 + 11 : 16 + 15] = y[-4:]
    assert audit._checked(y, _cued)[-2] == 1


def test_revisions_and_unlabeled():
    pairs = dict(lexical=(1, 3), short_only=(3, 4), cued=(1, 3))
    for task in ("update", "updated"):
        r = audit._counts(task, (1, 3), (pairs, 1, 0, 1))
        assert r["lexical_stale_then_latest"] == r["cued_latest_second"] == 1
        assert r["short_only_latest_first"] == r["short_only_all_required_top2"] == 1
        assert not r["lexical_to_short_only_losses"]
        assert not r["short_only_both_records"]
    reverse = dict.fromkeys(audit.METHODS, (3, 1))
    r = audit._counts("updated", (1, 3), (reverse, 1, 1, 1))
    assert r["lexical_latest_then_stale"] == 1
    none = audit._counts("removed", (), (pairs, 1, 0, 1))
    assert not none["labeled"] and none["lexical_to_short_only_changed"] == 1
    assert not any(k.endswith(("gains", "losses", "top2")) for k in none)


@pytest.mark.parametrize("field", ["chosen", "local_pair", "long_match", "native_pair"])
def test_reject_wrong_decision_or_diagnostics(field):
    def bad(x, pos, info):
        trained, chosen = _cued(x, pos, info)
        if field == "chosen":
            chosen = chosen.flip(-1)
        elif field == "long_match":
            info[field] = ~info[field]
        else:
            info[field] = info[field].flip(-1)
        return trained, chosen

    with pytest.raises(ValueError):
        audit._checked(np.arange(4096, dtype=np.int32), bad)


def _mock(monkeypatch):
    rows = []
    for d, i, task in audit.linked._inventory():
        x = np.arange(16384, dtype=np.int32) + i + d * 100
        annotations = []
        for j in range(16):
            cut = 14432 + 128 * j
            pos = 128 * (j + 1)
            evidence = [pos] if task == "span" else [pos, pos + 4096]
            for p in evidence:
                x[p : p + 8] = x[cut - 8 : cut]
            annotations.append(dict(answer=(cut, cut + 4), evidence=evidence))
        meta = dict(
            domain=audit.linked.LANGUAGES[d],
            id=i,
            task=task,
            fingerprint=audit.linked._fingerprint(x, annotations),
        )
        rows.append((meta, x, annotations))
    monkeypatch.setattr(audit.linked, "documents", lambda *args: iter(rows))
    monkeypatch.setattr(audit.linked, "BINDINGS", audit.linked._commitment([m for m, _, _ in rows]))
    docs = np.arange(16384, dtype=np.uint32) + np.arange(40, dtype=np.uint32).reshape(2, 20, 1)
    monkeypatch.setattr(audit.layout, "_documents", lambda p: docs)
    monkeypatch.setattr(audit.layout, "commitment", lambda *args: audit.routes.PANEL)
    return rows


def test_completeness_and_disclosure(monkeypatch):
    _mock(monkeypatch)
    report = audit.evaluate(None, cued=_cued)
    assert len(report["decision_digest"]) == 64
    assert all(r["reference_checked"] == r["labeled"] == 128 for r in report["linked"].values())
    direct = report["bindings"]
    assert all(r["queries"] == r["reference_checked"] == 40 for r in direct.values())
    assert direct["removed"]["labeled"] == 0
    assert direct["unrelated"]["lexical_all_required_top2"] == 40
    assert direct["updated"]["lexical_both_records"] == 40
    for group in (direct, report["linked"]):
        for r in group.values():
            assert all(type(n) is int for n in r.values())
    assert all(key not in json.dumps(report) for key in ("answer", "fingerprint", "prompt"))


def test_commitment_drift_blocks_decisions(monkeypatch):
    rows = _mock(monkeypatch)
    rows[-1][1][-1] += 1
    with pytest.raises(ValueError, match="linked commitment"):
        audit.evaluate(None, cued=_cued)
    rows[-1][1][-1] -= 1
    monkeypatch.setattr(audit.layout, "commitment", lambda *args: "different")
    with pytest.raises(ValueError, match="direct commitment"):
        audit.evaluate(None, cued=_cued)
