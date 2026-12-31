from copy import deepcopy
import hashlib

import numpy as np
import pytest

from source_131 import run, trajectory as tr


def proof(step):
    return dict(
        seed=42,
        step=step,
        cap=run.CAPS[step],
        split="development",
        ticket=run.parent.window.TICKET,
        readers={
            arm: dict(reported_gate=True, blocked=False, checkpoint=str(i) * 64)
            for i, arm in enumerate(run.parent.window.ARMS)
        },
    )


def test_checks_both_authorizations_and_primary_probes(monkeypatch, tmp_path):
    holder = {"probe": True}
    monkeypatch.setattr(run.gates, "read", lambda path: {})
    monkeypatch.setattr(run.gates, "_file", lambda p, n: p / n)
    monkeypatch.setattr(
        run.parent.window,
        "take",
        lambda root, arm, step, ticket, pin: (proof(step)["readers"][arm], None),
    )

    def audit(folder, step, *, ticket, expected, parent):
        arm = folder.name.split("-")[-2].upper()
        return dict(
            through=step,
            arm=arm,
            chain=f"{arm}-{step}",
            passed=None if step == 128 else True,
            gates=[
                dict(
                    step=step,
                    width=run.CAPS.get(step),
                    primary=True,
                    passed=True,
                    probe_131072=holder["probe"] if step == 10882 else None,
                )
            ],
        )

    monkeypatch.setattr(run.gates, "audit", audit)
    for k, n in ((10882, 3), (11394, 4)):
        table = run.admit(tmp_path, proof(k))
        assert len(table["F2"]) == n and table["F2"][-1] == f"F2-{k}"
    reference = proof(10882)
    reference["readers"]["H2"]["blocked"] = 10882
    chain = run.admit(tmp_path, reference)
    reference["readers"] = {"F2": reference["readers"]["F2"]}
    assert chain == run.admit(tmp_path, reference)
    reference["readers"]["F2"]["checkpoint"] = "f" * 64
    with pytest.raises(ValueError, match="F2 evidence changed"):
        run.admit(tmp_path, reference)
    holder["probe"] = None
    for k in run.STEPS:
        with pytest.raises(ValueError, match="missing 131K"):
            run.admit(tmp_path, proof(k))
    p = proof(10882)
    p["readers"]["F2"]["blocked"] = 10882
    with pytest.raises(ValueError, match="unpromoted"):
        run.admit(tmp_path, p)
    p = proof(11394)
    p["step"] = 11650
    with pytest.raises(ValueError, match="unpromoted"):
        run.admit(tmp_path, p)


def test_snapshot_requires_receipt_and_exact_shape(tmp_path):
    data = np.arange(2 * 18 * 256, dtype=np.float32).reshape(2, 18, 256)
    flags = np.zeros((2, 7, 8), dtype=np.bool_)
    routes = np.arange(96).reshape(2, 3, 8, 2).tolist()
    sample = run.encode(0, data, flags, routes)
    x, y, pin = run.decode(0, sample)
    np.testing.assert_array_equal(x, data)
    np.testing.assert_array_equal(y, flags)
    assert pin == run.digest(routes)
    with pytest.raises(ValueError, match="misplaced"):
        run.decode(1, sample)
    with pytest.raises(ValueError, match="incorrect"):
        run.decode(0, {**sample, "likelihood": ""})
    with pytest.raises(ValueError, match="incorrect"):
        run.decode(0, {**sample, "flags": flags.astype(int).tolist()})
    chain = hashlib.sha256()
    for name, piece in zip(run.FILES[:2], [{"header": 1}, sample], strict=True):
        run.parent.custody.emit(tmp_path / name, piece)
        run.parent.custody.consume(chain, tmp_path / name)
    with pytest.raises(ValueError, match="receipt"):
        run.snapshot(tmp_path, None, False)
    with pytest.raises(ValueError, match="incomplete"):
        run.snapshot(tmp_path, chain.hexdigest(), True)
    records, verified = run.snapshot(tmp_path, chain.hexdigest(), False)
    assert records[-1] == sample and verified.hexdigest() == chain.hexdigest()


def test_ordered_gates_and_independent_sources():
    def report(n, i):
        binding = dict.fromkeys(tr.COMMON, "value")
        binding.update(
            not_before=11395,
            split="training",
            seed=42,
            arm="F2",
            step=n,
            trained=run.CAPS[n],
            scored=131072,
            checkpoint=str(n),
            profile=str(n),
            gate_chains={a: list(range(i)) for a in ("F2",)},
        )
        return dict(binding=binding, receipt=str(n))

    a, b = report(10882, 3), report(11394, 4)
    tr.same_cohort(a, b)
    for k in ("profile", "checkpoint", "step"):
        altered = deepcopy(b)
        altered["binding"][k] = a["binding"][k]
        with pytest.raises(ValueError, match="different"):
            tr.same_cohort(a, altered)
    b["binding"]["gate_chains"]["F2"][1] += 1
    with pytest.raises(ValueError, match="different"):
        tr.same_cohort(a, b)


def test_implementation_is_bound():
    assert len(run.implementation()) == 64
