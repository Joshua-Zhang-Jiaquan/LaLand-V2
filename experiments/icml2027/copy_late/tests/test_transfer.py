from copy import deepcopy

import pytest

from copy_late import development, fit


def model_case():
    """Fabricated fit sufficient for verifying the handoff boundary only."""
    report = dict(
        binding=fit.registration(),
        receipt="0" * 64,
        records=512,
        max_deployed_absolute_error=0.0001,
        results=dict(
            eligible_development=True,
            fits={"fixture": True},
            effects={
                "16K": {
                    "all": {
                        "C_minus_D": {"ci95": [0.1, 0.3]},
                        "A_minus_D": {"mean": 0.2},
                    }
                }
            },
        ),
    )
    token = "a" * 64
    proof = dict(
        aggregate=token,
        receipt=report["receipt"],
        eligible_development=True,
        torch=str(development.torch.__version__),
        numpy=str(development.np.__version__),
        sample_split="training",
        audit=[
            dict(
                cohort=k,
                width=n,
                scored=256,
                cuts_passed=[0, 11],
                deployed_max_absolute_nats=1e-4,
                max_normalization_error=1e-15,
                max_absolute_nats={
                    method: 1e-12
                    for method in (*development.original.ALL, "C_minus_D", "A_minus_D")
                },
            )
            for k, n in (("screen", 16384), ("early", 16384), ("early", 4096))
        ],
    )
    return report, token, proof


def test_statistical_boundary():
    r, h, p = model_case()
    assert development.validate(r, h, p) == {"fixture": True}
    for key, field, value in (
        ("C_minus_D", "ci95", [0.0, 0.2]),
        ("A_minus_D", "mean", 0.0),
    ):
        other = deepcopy(r)
        other["results"]["effects"]["16K"]["all"][key][field] = value
        with pytest.raises(ValueError, match="missing late gain"):
            development.validate(other, h, p)
    r["binding"]["step"] = 2048
    with pytest.raises(ValueError, match="late training ineligible"):
        development.validate(r, h, p)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p.update(receipt="1" * 64),
        lambda p: p.update(aggregate="b" * 64),
        lambda p: p.update(sample_split="dev"),
        lambda p: p["audit"].pop(),
        lambda p: p["audit"][1].update(cuts_passed=[0]),
        lambda p: p["audit"][1].update(max_absolute_nats={"A": 1e-12}),
        lambda p: p["audit"][1].update(max_normalization_error=0.001),
    ],
)
def test_numerical_boundary(mutate):
    r, h, p = model_case()
    mutate(p)
    with pytest.raises(ValueError):
        development.validate(r, h, p)


def test_no_development_before_gates(monkeypatch, tmp_path):
    r, h, p = model_case()
    r["results"]["eligible_development"] = False

    def never(*args, **kwargs):
        pytest.fail("accessed development before training gate")

    monkeypatch.setattr(development, "read", lambda f, _: r if f == "r" else p)
    monkeypatch.setattr(development.original.parent, "verified", never)
    with pytest.raises(ValueError, match="late training ineligible"):
        development.material(
            tmp_path, tmp_path, report="r", expected=h, proof="p", verified=h
        )
