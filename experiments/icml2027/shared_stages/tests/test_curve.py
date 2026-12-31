"""Public-only checks of the fixed same-text comparison and its provenance."""

import json
from pathlib import Path

import pytest

from shared_stages import curve as c


def records():
    step = next(reversed(c.PINS))
    result = json.loads((c.HERE / f"evidence/f2-{step}.json").read_bytes())
    early = c.read(c.HERE.parent / "shared_overlay/paired-9728.json", c.OLD)["results"]
    mark = c.HERE.parent / f"boundary_snapshot/evidence/F2-{step}.json"
    return step, result, early, json.loads(mark.read_bytes())


def test_public_trajectory():
    report = c.render()
    assert (c.HERE / "TRAJECTORY.md").read_text() == report
    assert report.count("](evidence/f2-") == 4 * len(c.PINS)
    assert report.count("](../shared_overlay/paired-9728.json)") == 4


@pytest.mark.parametrize(
    "fault",
    [
        "signs",
        "wrong-model",
        "old-gap",
        "domain-swap",
        "draws",
        "units",
        "width",
        "terminal",
        "native-score",
        "sample",
        "policy",
        "pointer",
        "boundary",
    ],
)
def test_malformed_comparison(fault):
    step, data, old, mark = records()
    f2 = data["readers"]["F2"]
    if fault == "signs":
        f2["gap"]["base"]["positive"] += 1
    if fault == "wrong-model":
        data["reference"] = "Qwen3.5-4B-Base"
    if fault == "old-gap":
        old["gaps"]["fixed"]["mean"] += 0.01
    if fault == "domain-swap":
        d = f2["native"]["base"]["by_domain"]
        d["qa"], d["math"] = d["math"], d["qa"]
    if fault == "draws":
        data["draws"] = 100
    if fault == "units":
        data["units"] = "nats per token"
    if fault == "width":
        mark["width"] *= 2
    if fault == "terminal":
        mark["reported_gate"] = False
    if fault == "native-score":
        f2["native"]["fixed"]["mean"] = float("nan")
    if fault == "sample":
        data["documents"] = 15
    if fault == "policy":
        f2["gap_reduction_by_policy"]["posterior"]["mean"] -= 0.01
    if fault == "pointer":
        f2["pointer_gain"]["base"]["mean"] = 0.0
    if fault == "boundary":
        mark["checkpoint"] = "0" * 64
    with pytest.raises(ValueError):
        c.check(step, data, old, mark)


def test_refuse_unverified_bytes(tmp_path: Path):
    file = tmp_path / "tampered"
    file.write_text("{}")
    with pytest.raises(ValueError):
        c.read(file, c.OLD)
    assert c.read(file, c.sha256(b"{}").hexdigest()) == {}
    indirect = tmp_path / "indirect"
    indirect.symlink_to(file)
    with pytest.raises(ValueError):
        c.read(indirect, c.sha256(b"{}").hexdigest())
