"""Synthetic per-document inputs for the complete fixed-size analysis."""

from copy import deepcopy
import json
import os

import numpy as np
import pytest

from context_dev import archive, estimates, score, replay
from context_dev.__main__ import inputs
from evaluation.long_context import digest


def fake(index=0, *, r8=False, ar=False):
    h = digest(["checkpoint", index])
    cfg = dict(
        config=digest(["config", index]),
        family="linear" if ar else None,
        decoder="ar" if ar else "diffusion",
        refinement="none" if ar else "deterministic",
        tied=None if ar else True,
        rounds=1 if ar else 2,
        location=None if ar else "persistent",
        copy_dim=0 if ar else 64,
    )
    ident = dict(
        sha256=h,
        arm="synthetic" + str(index),
        model="controls" if ar else "research",
        source=digest(["trainer", index]),
        step=512,
        positions=512 * 524288,
        seed=42,
        parameters=200000000,
        copy_dim=cfg["copy_dim"],
        evaluator=archive.frozen.source_id(),
        config=cfg["config"],
        release=digest("release"),
        sidecar=digest(["side", index]),
        recipe=digest(["r", index]),
    )
    observer = score.source_id()
    parts = []
    for rank in range(8):
        document = []
        probes = []
        for d, domain in enumerate(score.DOMAINS):
            for j in range(64):
                if (j // 2) % 8 != rank:
                    continue
                modes = {}
                for k, c in zip(score.MODES, (0.25, 0.0, 0.10), strict=True):
                    nll = 1.0 + d * 0.2 + j / 128 + c + index / 100
                    modes[k] = dict(nll=nll, first=nll + 0.02, accuracy=0.125)
                    if not ar:
                        modes[k]["masked"] = nll + 0.2
                document.append(
                    dict(
                        domain=domain,
                        id=j,
                        tokens=256,
                        bytes=512,
                        source=digest([domain, j]),
                        suffix=digest(["target", domain, j]),
                        local=digest(["local", domain, j]),
                        shuffled=digest(["perm", domain, j]),
                        scores=modes,
                    )
                )
            if d > 1:
                continue
            for j in range(rank, 20, 8):
                p = 128 * int((0.5 + j % 10) / 10 * 125)
                probes.append(
                    dict(
                        domain=domain,
                        id=j,
                        position=p,
                        gap=16384 - 52 - p,
                        remote=p + 12 <= 12288,
                        source=digest([domain, j]),
                        prompt=digest(["probe", domain, j]),
                        target=digest(["y", domain, j]),
                        scores=dict(
                            intact=dict(
                                first_nll=2.0, answer_nll=2.1, first=1, exact=int(j % 2 == 0)
                            ),
                            removed=dict(first_nll=3.0, answer_nll=3.4, first=0, exact=0),
                        ),
                    )
                )
        data = dict(language=document, evidence=probes)
        modes = dict(native=data)
        checks = None
        if r8:
            modes["diagnostic_r8"] = deepcopy(data)
            for r in modes["diagnostic_r8"]["language"]:
                r["scores"]["full"]["nll"] -= 0.01
            mark = dict(state=digest("weight"), native=digest("native"), diagnostic=digest("r8"))
            checks = dict(before=mark, after=dict(mark))
        parts.append(
            dict(
                version=score.VERSION,
                split="development",
                panel=score.PANEL_PIN,
                tokenizer=score.TOKENIZER_PIN,
                source=observer,
                checkpoint=h,
                model=cfg,
                world=8,
                rank=rank,
                extrapolate=r8,
                checks=checks,
                modes=modes,
            )
        )
    return dict(
        checkpoint=ident,
        parts=parts,
        hardware=dict(
            device="H100 synthetic", world=8, precision="bf16", torch="mock", cuda="mock"
        ),
    )


def test_full_intervals_and_strata():
    report = estimates.aggregate(fake(r8=True)["parts"])
    natural = report["native"]["natural"]
    overall = natural["overall"]
    assert overall["documents"] == 256 and len(natural["domains"]) == 4
    assert all(d["documents"] == 64 for d in natural["domains"].values())
    m = overall["metrics"]
    assert m["short_minus_full_nll"]["ci95"] == pytest.approx([0.25, 0.25])
    assert m["shuffled_minus_full_nll"]["estimate"] == pytest.approx(0.1)
    assert m["full_bits_per_byte"]["estimate"] == pytest.approx(
        m["full_nll"]["estimate"] / 2 / np.log(2)
    )
    assert m["full_causal_perplexity"]["estimate"] == pytest.approx(
        np.exp(m["full_nll"]["estimate"])
    )
    # Independent reconstruction of the document draw order and equal domain weights.
    rng = np.random.default_rng(2027)
    draws = sum(1 + d * 0.2 + rng.integers(0, 64, (10000, 64)).mean(1) / 128 for d in range(4)) / 4
    assert m["full_nll"]["ci95"] == pytest.approx(np.quantile(draws, [0.025, 0.975]))
    controlled = report["native"]["controlled"]
    assert controlled["all"]["overall"]["documents"] == 40
    assert controlled["remote"]["domains"]["chinese"]["documents"] == 16
    assert controlled["local"]["domains"]["english"]["documents"] == 4
    assert controlled["all"]["overall"]["metrics"]["net_exact"]["estimate"] == 0.5
    assert controlled["all"]["overall"]["metrics"]["removed_minus_intact_answer_nll"][
        "estimate"
    ] == pytest.approx(1.3)
    diag = report["diagnostic_r8_vs_native"]["natural"]["overall"]["metrics"]
    assert diag["full_nll_decrease"]["ci95"] == pytest.approx([0.01, 0.01])


def test_ar_and_diffusion_keep_common_causal_scores():
    a, b = fake(), fake(1, ar=True)
    contrast = estimates.compare(a["parts"], b["parts"])
    assert contrast["depth"] == "native"
    m = contrast["natural"]["overall"]["metrics"]
    assert "full_masked_ce_decrease" not in m
    assert m["full_nll_decrease"]["ci95"] == pytest.approx([0.01, 0.01])
    b["parts"][0]["modes"]["native"]["language"][0]["shuffled"] = digest("wrong")
    with pytest.raises(ValueError, match="unpaired"):
        estimates.compare(a["parts"], b["parts"])


@pytest.mark.parametrize(
    "key", ["missing", "rank", "source", "mutation", "weight", "sample", "label", "gap", "identity"]
)
def test_reject_contaminated_records(key):
    rows = fake(r8=True)["parts"]
    first = rows[0]
    mode = first["modes"]["diagnostic_r8"]
    if key == "missing":
        mode["language"].pop()
    if key == "rank":
        first["rank"] = 2
    if key == "source":
        first["source"] = digest("other")
    if key == "mutation":
        first["checks"]["after"]["state"] = digest("different")
    if key == "weight":
        for when in ("before", "after"):
            first["checks"][when]["state"] = digest("different")
    if key == "sample":
        mode["language"][0]["suffix"] = digest("changed")
    if key == "label":
        mode["evidence"][0]["scores"]["removed"]["prediction"] = "forbidden"
    if key == "gap":
        mode["evidence"][0]["gap"] += 16
    if key == "identity":
        first["split"] = "confirmation"
    with pytest.raises(ValueError):
        estimates.collect(rows)


def test_private_to_aggregate_only_independent_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(estimates, "DRAWS", 100)
    records = [fake(), fake(1, ar=True)]
    out = tmp_path / "private"
    out.mkdir()
    files = {
        archive._filename(i): archive.save(out / archive._filename(i), r)
        for i, r in enumerate(records)
    }
    pin = archive.finish(out, records, files, 30.0)
    rebuilt = archive.verify(out, pin)
    assert len(rebuilt["entries"]) == 2 and len(rebuilt["versus_first"]) == 1

    def inspect(obj):
        if isinstance(obj, dict):
            assert not (
                obj.keys()
                & {
                    "prompt",
                    "target",
                    "suffix",
                    "id",
                    "parts",
                    "scores",
                    "position",
                    "tokens",
                    "prediction",
                    "language",
                    "evidence",
                    "modes",
                }
            )
            for value in obj.values():
                inspect(value)
        if isinstance(obj, list):
            for value in obj:
                inspect(value)

    inspect(rebuilt)
    dest = tmp_path / "review.json"
    old = os.umask(0o077)
    try:
        replay.main(["--out", str(out), "--receipt", pin, "--dest", str(dest)])
    finally:
        os.umask(old)
    assert dest.read_bytes() == (out / "aggregate.json").read_bytes()
    point = records[0]["parts"][0]["modes"]["native"]["language"][0]["scores"]["short"]
    point["nll"] += 1.0
    path = out / "private-000.json"
    path.write_bytes(archive.encode(records[0]))
    with pytest.raises(ValueError, match="file mismatch"):
        archive.verify(out, pin)
    complete = archive.read(out / "complete.json", pin)
    complete["files"][path.name] = archive.hashlib.sha256(path.read_bytes()).hexdigest()
    (out / "complete.json").write_bytes(archive.encode(complete))
    new = archive.hashlib.sha256((out / "complete.json").read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="replay mismatch"):
        archive.verify(out, new)


def test_sidecar_identity_and_r8_guard(tmp_path):
    paths = []
    pins = []
    for i in (0, 1):
        p = tmp_path / f"fake{i}.pt"
        p.touch()
        paths.append(p)
        pins.append(digest(i))
        p.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    sha256=pins[-1],
                    recipe=dict(model="research"),
                    config=dict(tied=True, refinement="deterministic", rounds=2),
                )
            )
        )
    assert len(inputs(paths, pins, False)) == 2
    assert len(inputs(paths[:1], pins[:1], True)) == 1
    with pytest.raises(ValueError, match="one checkpoint"):
        inputs(paths, pins, True)
    with pytest.raises(ValueError, match="wrong"):
        inputs(paths, pins[::-1], False)
    with pytest.raises(ValueError, match="duplicate"):
        inputs([paths[0], paths[0]], None, False)
