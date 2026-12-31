import json
import numpy as np
import pytest
from address_state import analysis as original
from pointer_posterior import panel, stats


def synthetic():
    size = original.TOTAL
    rng = np.random.default_rng(14)
    mask = rng.binomial(1, 0.5, size=(size, 8)).astype(bool)
    a, b = rng.uniform(1.0, 4.0, size=(2, size, 8, 32))
    b[~mask] = a[~mask]
    raw = np.stack([a, b, a, np.full_like(a, 3.0)], axis=1)
    prior = []
    for i in range(size):

        def project(stat):
            vals = np.full((8, 3, 2), 3.0)
            vals[:, 1, 0] = stat(b[i])
            vals[:, 2, 0] = stat(a[i])
            return vals.tolist()

        r = dict(
            group=(mask[i].astype(int) * 2).tolist(),
            redirected=mask[i].tolist(),
            first=project(lambda x: x[:, 0]),
            mean=project(lambda x: x.mean(1)),
        )
        prior.append(dict(suffix=r, cued=r, long_match=[False] * 8))
    return raw, prior


def test_serialization_and_deployment_receipts():
    data, prior = synthetic()
    raw = data[0].copy()
    # Match the CPU reduction in verify_baseline exactly.
    import torch

    real = torch.from_numpy(raw[2:]).permute(1, 2, 0).contiguous().mean(1)
    for j, v in enumerate(real.tolist()):
        prior[0]["cued"]["mean"][j][2] = v
    measure = dict(
        denoise=1,
        logits=4,
        projected=256,
        changed=sum(prior[0]["cued"]["redirected"]),
        max_deployment_delta=0.0,
    )
    row = panel.packet(0, raw, measure)
    record = json.loads(json.dumps(row))
    assert np.array_equal(raw, panel.unpack(0, record, prior[0]))
    with pytest.raises(ValueError, match="order"):
        panel.unpack(3, record, prior[0])
    row["measures"]["projected"] = 512
    with pytest.raises(ValueError, match="cost"):
        panel.unpack(0, row, prior[0])


def test_when_heads_replicate_two_readers_results_must_agree():
    raw, prior = synthetic()
    observations, metrics = stats.observations(raw, prior)
    assert metrics["decoder_calls"] == 236
    assert metrics["vocabulary_rows"] == 60416
    assert metrics["max_abs_independent_nats"] < 1e-9
    for entries in observations.values():
        np.testing.assert_allclose(
            entries["posterior"], entries["address_mix"], atol=1e-11, rtol=0
        )
    info = stats.summary(observations, metrics, original.bootstrap())
    previous = original.summarize_policy(
        original.assigned(prior)[0], original.bootstrap()
    )
    panel.gate_check(previous, info)
    previous["later"]["nll"]["short"] -= 0.0001
    with pytest.raises(ValueError, match="loss"):
        panel.gate_check(previous, info)


def test_alternate_without_address_change_is_rejected():
    x, prior = synthetic()
    x[:, 1] += 1.0
    with pytest.raises(ValueError, match="unchanged"):
        stats.observations(x, prior)


def test_interaction_retains_pairing_and_sign():
    x, prior = synthetic()
    means, _ = stats.observations(x, prior)
    better = {k: {**v, "posterior": v["posterior"] - 0.01} for k, v in means.items()}
    table = stats.interaction(means, better)
    for part in table.values():
        assert part["F1_minus_F2_posterior"]["ci95"] == pytest.approx([0.01, 0.01])
        assert part["F2_minus_F1_effects"]["cued_minus_posterior"][
            "ci95"
        ] == pytest.approx([0.01, 0.01])
        assert part["F2_minus_F1_effects"]["address_mix_gain"]["mean"] == 0.0


def test_influence_preserves_equal_domain_weight_after_a_deletion():
    from pointer_posterior import paired

    s = np.arange(original.TOTAL, dtype=np.float64).reshape(4, -1) ** 2
    result = paired.distribution(s.ravel())
    literal = []
    for d in range(4):
        for j in range(s.shape[1]):
            literal.append(
                np.mean(
                    [
                        np.delete(row, j).mean() if i == d else row.mean()
                        for i, row in enumerate(s)
                    ]
                )
            )
    assert result["leave_one_document_range"] == pytest.approx(
        [min(literal), max(literal)]
    )
    assert list(result["leave_one_domain"].values()) == pytest.approx(
        [np.delete(s, k, axis=0).mean() for k in range(4)]
    )
    with pytest.raises(ValueError, match="differences"):
        paired.distribution(np.zeros((original.TOTAL, 1)))


def test_pair_identity_and_independent_observation_checks():
    from pointer_posterior import paired, qualify

    x, prior = synthetic()
    means, usage = stats.observations(x, prior)

    def packet(arm, gain):
        record = qualify.binding(arm)
        binding = dict(
            model=record["identity"],
            panel=original.PANEL,
            inputs=record["evidence"],
            proof=panel.PROOF,
            reference=panel.REFERENCE,
            split="development",
            precision="cpu-bf16",
            version="shared-pointer-v1",
            implementation="d" * 64,
            prior=original.PINS[arm + "-8834"],
        )
        scores = {
            k: {**v, "posterior": v["posterior"] - gain} for k, v in means.items()
        }
        return (
            dict(
                binding=binding,
                documents=236,
                targets=236 * 256,
                seed=42,
                domains=4,
                draws=10000,
                receipt=arm,
                **stats.summary(scores, usage, original.bootstrap()),
            ),
            scores,
        )

    a, b = packet("F1", 0), packet("F2", 0.02)
    table = paired.join(dict(F1=a, F2=b))
    assert table["paired"]["all"]["F2_minus_F1_effects"]["cued_minus_posterior"][
        "mean"
    ] == pytest.approx(0.02)
    with pytest.raises(ValueError, match="identity"):
        paired.join(dict(F1=b, F2=a))
    with pytest.raises(ValueError, match="both readers"):
        paired.join(dict(F1=a))
    b[0]["binding"]["implementation"] = "wrong"
    with pytest.raises(ValueError, match="unmatched"):
        paired.join(dict(F1=a, F2=b))
    b[0]["results"]["all"]["nll"]["cued"] += 1
    with pytest.raises(ValueError, match="observations"):
        paired.join(dict(F1=a, F2=b))


def test_joint_replay_never_forward(monkeypatch, tmp_path):
    from pointer_posterior import paired

    calls = []

    def record(root, pilot, archive, folder, arm, receipt, replay):
        assert replay is True and folder == archive / f"prob-2ptr-{arm}-8834"
        calls.append((arm, receipt))
        return arm

    monkeypatch.setattr(panel, "study", record)
    monkeypatch.setattr(paired, "join", dict)
    assert paired.study(tmp_path, tmp_path, tmp_path, "x", "y") == dict(
        F1="F1", F2="F2"
    )
    assert calls == [("F1", "x"), ("F2", "y")]
