import numpy as np
import pytest
import torch

from source_far import analysis, effects, progression, summarize, run, observation
from donor_65 import score as donor


def metadata():
    labels = [
        d
        for d, n in zip(analysis.DOMAINS, analysis.SIZES, strict=True)
        for _ in range(n)
    ]
    repeats = [[("absent", "absent") for _ in range(8)] for _ in range(110)]
    for row in repeats[:11]:
        row[0] = ("4K", "absent")
    return labels, repeats


def test_zero_and_direction():
    base = np.full((110, 26, 256), 4.0)
    measured = base.copy()
    measured[:, 6] -= 0.25
    measured[:, 11] += 0.5
    measured[::2, 8] += 0.5
    measured[1::2, 8] -= 0.5
    flags = np.zeros((110, 3, 8), np.bool_)
    context = (flags, *metadata())
    report = summarize(measured, *context)
    assert (
        report["isolation"]["original_isolated"]
        and report["isolation"]["ordinary"]["max_abs"] == 0
    )
    for part in ("all", "first", "later"):
        item = report["contrasts"][part]
        np.testing.assert_allclose(item["isolated"]["ci95"], [0.75, 0.75], atol=1e-12)
        assert item["native_identity"]["ci95"] == [0, 0]
        assert item["forced_gain_off"]["mean"] == 0.25
    assert report["no_full_repeat"]["blocks"] == 869
    assert report["no_full_repeat"]["means"]["isolated"] == 0.75
    measured[:, 12] += 0.125
    assert not summarize(measured, *context)["isolation"]["original_numerical_check"]
    trial = progression(base, flags, measured, *context)
    assert trial["original_checks"] is False and trial["buffered_checks"] is True
    assert trial["contrasts"]["all"]["isolated"]["mean"] == 0.625
    assert effects(measured)["forced_zero"][0, 0] == 0.125


def test_independent_native_verification():
    x = np.full((2, 26, 256), 3.0, np.float32)
    reference = np.full((2, 8, 2, 256), 3.0)
    flags = np.zeros((2, 3, 8), np.bool_)
    entry = run.encode(0, x, flags)
    np.testing.assert_array_equal(run.decode(0, entry, reference)[0], x)
    for channel in (0, 1, 3, 4):
        changed = x.copy()
        changed[1, channel, 8] += 0.25
        with pytest.raises(ValueError, match="native input"):
            run.decode(0, run.encode(0, changed, flags), reference)
    with pytest.raises(ValueError, match="reordered"):
        run.decode(1, entry, reference)


def test_small_reference_reproduces_native_and_zero_controls():
    from cycle_four.model import make
    from confirmation_training.binding import bind

    torch.manual_seed(1729)
    m = make("F2", "tiny").eval()
    x = torch.randint(0, 80, (2, 8192))
    score = torch.inference_mode()(
        bind(
            donor.score.__wrapped__,
            SHORT=4096,
            REMOTE=4096,
            CROP=8192,
            longer=bind(donor.longer, REMOTE=4096),
        )
    )
    with (
        torch.inference_mode(),
        torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
    ):
        rows = score(m, x, audit=True)
        probe, flags = observation.measure(m, x, tail=4096, audit=True)
        np.testing.assert_array_equal(probe[:, :13], np.stack([v for v, _ in rows]))
        assert not flags[:, 2].any()
        assert not (flags[:, 1] & ~flags[:, 0]).any()
        assert flags[:, 1].any()
        for j, (v, _) in enumerate(rows):
            np.testing.assert_array_equal(v[7], probe[j, 23])
            changed = torch.cat([x[1 - j, :4096], x[j, -4096:]])[None]
            direct = donor.read(m, changed, m.commit(changed[:, :-256]))[1].numpy()
            np.testing.assert_array_equal(direct, v[8:10])


def test_context_and_identity_interactions():
    raw = np.full((110, 26, 256), 5.0)
    raw[:, 13] += 1
    raw[:, 15] += 3
    raw[:, 17] -= 1
    raw[:, 16] += 1
    raw[:, 18] += 2
    e = effects(raw)
    for k, v in {
        "live_feedback_short": 1,
        "live_feedback_full": 3,
        "live_feedback_donated": -1,
        "live_feedback_context": 2,
        "live_feedback_identity": 4,
        "off_feedback_context": 1,
        "off_feedback_identity": -1,
    }.items():
        assert np.all(e[k] == v)


def test_refuse_after_training_or_changed_panel(monkeypatch):
    monkeypatch.setattr(
        run,
        "read",
        lambda *a: dict(binding=dict(step=10883, split="training", not_before=10883)),
    )
    with pytest.raises(ValueError, match="post-exposure"):
        run.attach(None, None, 10883, None, None, None, None)


def test_risk_mismatch_and_zero_threshold_are_separate():
    from source_far import isolation

    x = np.full((110, 26, 256), 5.0)
    x[0, 12, 1] += 1e-6
    flags = np.zeros((110, 3, 8), np.bool_)
    a = isolation(x, flags)
    assert a["original_numerical_check"] and not a["original_isolated"]
    assert not a["confined_to_boundary"] and a["buffered_isolated"]
    flags[0, 0, 0] = True
    flags[0, 2, 0] = True
    b = isolation(x, flags)
    assert b["confined_to_boundary"] and not b["buffered_isolated"]


def test_buffered_forced_identity_uses_own_cued_loss_and_no_feedback_terms():
    # Model paths 17 and 18 are single reads on a different donated prefix.
    raw = np.broadcast_to(
        np.arange(26, dtype=np.float32)[None, :, None], (110, 26, 256)
    ).copy()
    raw[:, 21] = 6.375
    raw[:, 5] = 4.25
    e = effects(raw)
    assert (e["buffered_forced_identity"] == 2.125).all()
    assert (e["forced_identity"] == 5.75).all()
    assert (e["forced_gain"] == -4.25).all()
    raw[:, 13:19] += 100
    np.testing.assert_array_equal(
        effects(raw)["buffered_forced_identity"], raw[:, 21] - raw[:, 5]
    )
