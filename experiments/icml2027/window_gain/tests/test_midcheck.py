import pytest

from window_gain.midcheck import HERE, audit, read, verify


def test_saved_checkpoint():
    step, positions, hours = verify(9088)
    assert (step, positions) == (9088, 4_897_629_184)
    assert hours == pytest.approx(149.282, abs=0.0005)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p, s, c: p["readers"]["F1"].update(checkpoint="f" * 64),
        lambda p, s, c: p["readers"]["F1"].update(corpus="f" * 64),
        lambda p, s, c: s["arms"]["H2"].update(through_trainer_hours=40),
        lambda p, s, c: s["arms"]["F1"].update(first=8955),
        lambda p, s, c: s["arms"]["F2"].update(stage=2),
        lambda p, s, c: c["measured"]["H1"].update(positions=42),
        lambda p, s, c: p["contrasts"]["F2_vs_F1"].update(mean=0.0),
        lambda p, s, c: p["contrasts"]["F2_context"]["by_domain"].update(english=0.0),
        lambda p, s, c: p["contrasts"]["H2_context"].update(ci95=[0.05, 0.01]),
        lambda p, s, c: c["measured"]["H1"].update(credited_hours=20),
    ],
)
def test_reject_mixed_series(mutate):
    base = read(HERE / "evidence/windows-8954.json")
    p = read(HERE / "evidence/ordinary-9088.json")
    s = read(HERE.parent / "efficiency_v4/steady-9088.json")
    c = read(HERE.parent / "efficiency_v4/through-9088.json")
    mutate(p, s, c)
    with pytest.raises(ValueError):
        audit(base, p, s, c)
