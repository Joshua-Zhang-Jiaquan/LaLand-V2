"""No checkpoint or corpora. Observe the unit, sign, identity and recovery constraints."""

import numpy as np
import pytest
import torch
from types import SimpleNamespace

from pointer_posterior.long import aggregate, series, run, score


def make():
    rng = np.random.default_rng(100)
    x = np.ones((40, 2, 8, 8, 32), dtype=np.float64) * 3.0
    r = np.zeros((40, 2, 8), dtype=bool)
    r[::2, :, ::2] = True
    # Give the alternate expert an entire easier block on the first member of each pair.
    x[:, :, 1][r] -= 1.0
    x[:, 1, 0:6] += 0.1
    x[:, :, 4] += rng.uniform(-0.01, 0.01, (40, 2, 8, 32))
    return x, r


def test_equal_pair_weights_and_donation_identity():
    x, mask = make()
    r = aggregate(x, mask)
    a = r["results"]["original"]["all"]
    gain = np.log((1 + np.e) / 2) / 4
    assert a["cue_gain"]["mean"] == pytest.approx(gain)
    assert a["cue_gain"]["ci95"] == pytest.approx([gain, gain])
    assert a["cue_gain"]["positive"] == 20
    assert r["results"]["penalty"]["all"]["static"]["mean"] == pytest.approx(0.1)
    assert r["results"]["penalty"]["all"]["gain_change"]["mean"] == pytest.approx(0.0)
    assert r["results"]["original"]["first"]["within_block"]["tied"] == 20
    assert r["usage"]["original"]["redirected"] == 80
    assert r["usage"]["donated"]["actual_extra_blocks"] == 160
    assert r["development"]["repair"]
    assert r["primary_sign"]["extreme"] == 2


def test_reject_changed_duplicates_or_short_history():
    x, r = make()
    r[0] = False
    with pytest.raises(ValueError, match="matching"):
        aggregate(x, r)
    x[3, 1, 7, 5, 1] -= 1
    with pytest.raises(ValueError, match="crop"):
        series(x)
    for wrong in [x[:39], x.astype(np.float32), x * np.nan]:
        with pytest.raises(ValueError, match="reciprocal"):
            series(wrong)


def test_archive_replay_and_audit_counts():
    x, r = make()
    old = np.zeros((40, 13, 256))
    original = x[:, :, [2, 3]].reshape(40, 2, 2, 256)
    old[:, 0] = x[:, 0, 7].reshape(40, 256)
    for i, k in enumerate((3, 8)):
        old[:, k] = x[:, i, 5].reshape(40, 256)

    def audit(k):
        return dict(
            denoise=1,
            projected=256,
            logits=4,
            changed=k,
            max_deployment_delta=0.0,
            verified_primary=True,
            dense_positions=32,
            mutations_checked=1,
            probability_error=1e-15,
            norm_error=1e-15,
            nats_error=1.0e-14,
        )

    proofs = [audit(int(v.sum())) for v in r[:2].reshape(4, 8)]
    routes = ["r" + str(i) for i in range(80)]
    for j, m in enumerate(proofs):
        m["routing"] = routes[j]
    packet = run.packet(0, x[:2], proofs)
    assert np.array_equal(x[:2], run.unpack(0, packet, old, original, r, routes))
    with pytest.raises(ValueError, match="ordinal"):
        run.unpack(1, packet, old, original, r, routes)
    with pytest.raises(ValueError, match="pages"):
        run.unpack(0, packet, old, original, r, routes[::-1])
    proofs[2]["verified_primary"] = False
    with pytest.raises(ValueError, match="arithmetic"):
        run.unpack(0, packet, old, original, r, routes)
    proofs[2]["verified_primary"] = True
    old[1, 8, 0] += 1.0
    with pytest.raises(ValueError, match="deployed"):
        run.unpack(0, packet, old, original, r, routes)


def test_cached_prefix_only_serves_identical_tokens():
    calls = []

    def write(x):
        calls.append(1)
        return "writer"

    net = SimpleNamespace(training=False, cfg=None, commit=write)
    x = torch.zeros((1, 65536 - 256), dtype=torch.long)
    p = score.FixedPrefix(net, x)
    assert p.commit(x.clone()) == "writer" and calls == [1]
    x[0, 0] += 1
    with pytest.raises(ValueError, match="prefix"):
        p.commit(x)


def test_ordered_pages_and_exact_redirects_are_committed():
    from confirmation_training.binding import bind
    from pointer_posterior import scoring

    assert callable(bind(scoring.score.__wrapped__, encode=None))
    a = torch.arange(16).view(1, 8, 2)
    b = a.clone()
    r = [False] * 7 + [True]
    base = score.routing(r, a, b)
    assert base != score.routing(r[::-1], a, b)
    assert base != score.routing(r, a.flip(-1), b)
    assert base != score.routing(r, a, b.flip(-1))
