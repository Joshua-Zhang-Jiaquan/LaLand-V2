"""Synthetic packets only. No panel files, model weights, devices or scheduler calls."""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace
import json
import numpy as np
import pytest
import torch

import architecture
from data import sha
from evaluation import linked, development as dev
from evaluation.tests.test_development import shard
from evaluation.tests.test_linked import mock_parts
from ops.controller import save
from seed_dev import aggregate, protocol as p, replay, verify


def baseline(monkeypatch):
    parts = mock_parts()
    docs = [r for pair in zip(*(x["records"] for x in parts), strict=True) for r in pair]
    for item in docs:
        item["fingerprint"] = "private-synthetic-" + item["fingerprint"]
        for row in item["answers"]:
            row.pop("oracle")
            row.pop("wrong")
    monkeypatch.setattr(linked, "BINDINGS", linked._commitment(docs))
    name = "shortlist_induced_top4"
    links = linked.linked_aggregate(
        [
            dict(parts[0], world=8, rank=r, oracle=False, region_metric=name, records=docs[r::8])
            for r in range(8)
        ]
    )
    x = shard()
    for trial in x["trials"]:
        trial["gap"] = 16384 - 52 - 128 * int((0.5 + trial["id"] % 10) / 10 * 125)
    rows = [
        dict(x, world=8, rank=r, region_metric=name, rows=x["rows"][r::8], trials=x["trials"][r::8])
        for r in range(8)
    ]
    return dict(dev.aggregate(rows), linked=links, hours=1.25)


def setup(tmp, original):
    path = tmp / "step-000512.pt"
    path.write_bytes(b"synthetic identity bytes only")
    checkpoint = sha(path)
    spec = p.spec()
    meta = dict(
        config=asdict(architecture.preset(**spec["config"]["architecture"])),
        recipe=p.config.Recipe(**spec["config"]).fixed(),
        source=p.TRAINER,
        hours=1.25,
        step=512,
        tokens=p.POSITIONS,
        seed=42,
        world=8,
        sha256=checkpoint,
        annotations=None,
        release_sha256=p.PAYLOAD,
        inventory=p.config.INVENTORY,
        long_dev=p.config.LONG_DEV,
        screen=p.frozen.diagnose.SCREEN,
    )
    summary = dict(
        split="development",
        status="complete",
        checkpoint=checkpoint,
        source=p.TRAINER,
        recipe=meta["recipe"],
        world=8,
        seed=42,
        step=512,
        positions=p.POSITIONS,
        params=p.PARAMETERS,
        intervals=[
            dict(
                last=512,
                positions=p.POSITIONS,
                development=p.report.causal_development(original, "research"),
            )
        ],
        receipt=dict(release=p.PAYLOAD, commit=p.ORIGIN, id=p.ARM, spec=p.registration()),
    )
    report = tmp / (p.ARM + ".json")
    dev_file = tmp / "dev-512.json"
    for target, value in [
        (path.with_suffix(".json"), meta),
        (report, summary),
        (dev_file, original),
    ]:
        save(target, value, exclusive=True)
    return SimpleNamespace(
        checkpoint=path,
        data=None,
        sha256=checkpoint,
        report=report,
        report_sha256=sha(report),
        dev_sha256=sha(dev_file),
        out=tmp / "out",
    )


def fake_workers(monkeypatch, raw):
    table = {}
    for item in raw["linked"]["records"]:
        d = linked.LANGUAGES.index(item["domain"])
        table[210000 + d * 10000 + 100 * item["id"]] = item["answers"]

    def fake_document(model, tokens, annotations, task, seed):
        historical = table[seed]
        changed = deepcopy(historical)
        for row in changed:
            row["learned"]["causal_nll"] += 0.25
            row["learned"]["masked_nll"] -= 0.125
            row["learned"]["first"] = 1
            if task == "update":
                row["learned"]["stale"] = 0
        return (
            historical,
            changed,
            dict(
                legacy_positions=16000,
                aligned_positions=16000 * 12,
                queries=16,
                latent_changed=15,
                latent_max_abs=0.01,
            ),
        )

    def fake_trials(model, x, d, j):
        row = raw["trials"][20 * d + j]
        return row, dict(row, nll=row["nll"] - 0.5, exact=1)

    def documents(root, rank, world):
        for doc in raw["linked"]["records"][rank::world]:
            yield {k: v for k, v in doc.items() if k != "answers"}, np.zeros(16384), [None] * 16

    monkeypatch.setattr(replay, "_compatible", lambda m: None)
    monkeypatch.setattr(dev, "panel", lambda root: np.zeros((2, 20, 1)))
    monkeypatch.setattr(linked, "documents", documents)
    monkeypatch.setattr(replay, "single_key", fake_trials)
    monkeypatch.setattr(replay, "document", fake_document)
    return [replay.evaluate(None, None, r, raw) for r in range(8)]


def test_complete_paired_readback_and_counts(tmp_path, monkeypatch):
    raw = baseline(monkeypatch)
    args = setup(tmp_path, raw)
    _, loaded = p.inputs(args)
    assert loaded == raw
    summary = aggregate.summarize(raw, fake_workers(monkeypatch, raw))
    stats = summary["linked"]["aligned_minus_legacy"]
    for key, delta in (
        ("causal_nll", 0.25),
        ("masked_nll", -0.125),
        ("first", 1),
        ("stale_rate", -1),
    ):
        result = stats["learned_" + key]
        assert result["estimate"] == delta and result["ci95"] == [delta, delta]
    probes = summary["single_key"]["aligned_minus_legacy"]
    assert probes["nll"]["estimate"] == -0.5
    assert probes["net"]["estimate"] == pytest.approx(0.8)
    assert summary["prefill"]["paired_routes"] == 672
    assert summary["prefill"]["latent_changed"] == 480
    args.out.mkdir()
    pin = verify.publish(args, summary, dict(fixture=True), 1.0)
    assert verify.verify(args, pin)["results"] == summary
    files = {p.name: p.read_text() for p in args.out.iterdir()}
    assert set(files) == {"complete.json", "aggregate.json"}
    output = json.dumps(files)
    assert "private-synthetic" not in output and "trial-" not in output
    assert "fingerprint" not in output and "records" not in output
    with pytest.raises(FileExistsError):
        verify.publish(args, summary, {}, 1.0)
    with pytest.raises(ValueError):
        verify.verify(args, "0" * 64)
    (args.out / "aggregate.json").write_text("{}")
    with pytest.raises(ValueError, match="changed receipt"):
        verify.verify(args, pin)


def test_reject_changed_endpoint_and_missing_shards(monkeypatch):
    raw = baseline(monkeypatch)
    workers = fake_workers(monkeypatch, raw)
    for edit in (
        lambda x: x.pop(),
        lambda x: x[-1].update(replay="f" * 64),
        lambda x: x[1]["records"][0]["answers"][1].update(selected=0),
        lambda x: x[1]["trials"][0].update(gap=20000),
        lambda x: x[4]["work"][0].update(queries=15),
        lambda x: x[3]["records"][1].update(id=39),
    ):
        bad = deepcopy(workers)
        edit(bad)
        with pytest.raises(ValueError):
            aggregate.summarize(raw, bad)
    changed = deepcopy(raw)
    changed["linked"]["records"][0]["answers"][0]["learned"]["masked_nll"] += 0.001
    with pytest.raises(ValueError, match="legacy linked answers"):
        replay.evaluate(None, None, 0, changed)


def test_pinned_original_only(tmp_path, monkeypatch):
    raw = baseline(monkeypatch)
    args = setup(tmp_path, raw)
    side = json.loads(args.checkpoint.with_suffix(".json").read_text())
    summary = json.loads(args.report.read_text())
    for edit in (
        dict(sha256="0" * 64),
        dict(report_sha256="a" * 64),
        dict(dev_sha256="0" * 64),
        dict(sha256=None),
    ):
        broken = SimpleNamespace(**dict(vars(args), **edit))
        with pytest.raises(ValueError):
            p.inputs(broken)
    for changes in (
        dict(release_sha256="0" * 64),
        dict(seed=43),
        dict(step=511),
        dict(annotations=True),
        dict(tokens=0),
        dict(source="a" * 64),
        dict(world=1),
        dict(split="test"),
        dict(recipe=dict(side["recipe"], id="s23-latent-s42")),
    ):
        with pytest.raises(ValueError):
            p.validate(dict(side, **changes), summary, args.sha256)
    for changes in (dict(commit="f" * 64), dict(id="s23-latent-s42"), dict(spec="f" * 64)):
        bad = dict(summary, receipt=dict(summary["receipt"], **changes))
        with pytest.raises(ValueError):
            p.validate(side, bad, args.sha256)
    summary["intervals"][0]["development"]["linked"]["overall"]["learned"]["causal_nll"] += 0.001
    save(args.report, summary)
    args.report_sha256 = sha(args.report)
    with pytest.raises(ValueError, match="does not reconcile"):
        p.inputs(args)


def test_device_adapter_and_loader_use_same_device(tmp_path, monkeypatch):
    args = setup(tmp_path, baseline(monkeypatch))
    pin, _ = p.inputs(args)
    observed = []

    @contextmanager
    def placed(device):
        observed.append(device)
        yield
        assert observed.pop() is device

    def loaded(path, root, device, rank):
        assert observed[-1] is device and device == torch.device("cuda", rank)
        model = SimpleNamespace(
            bos=SimpleNamespace(device=device),
            refiner=SimpleNamespace(target_basis=SimpleNamespace(device=device)),
            training=False,
        )
        return model, dict(
            arm=p.ARM,
            sha256=args.sha256,
            source=p.TRAINER,
            step=512,
            positions=p.POSITIONS,
            parameters=p.PARAMETERS,
            seed=42,
        )

    monkeypatch.setattr(p.latent_train, "place_basis", placed)
    monkeypatch.setattr(p.frozen, "load", loaded)
    p.load(args, 5, pin)
    assert not observed


def test_meta_shape_and_verified_adapter():
    with p.latent_train.place_basis("meta"), torch.device("meta"):
        m = p.config.Recipe(**p.spec()["config"]).build()
    assert sum(x.numel() for x in m.parameters()) == p.PARAMETERS
    assert m.refiner.target_basis.is_meta and "refiner.target_basis" not in m.state_dict()


def test_real_frozen_load_strict_state_and_placement_on_synthetic_cpu(tmp_path, monkeypatch):
    from .test_replay import tiny

    m = tiny()
    meta = dict(tokens=p.POSITIONS, step=512, seed=42, source=p.TRAINER)
    record = dict(model=m.state_dict(), meta=meta, optimizer={"state": {0: {}}})
    path = tmp_path / "artificial.pt"
    torch.save(record, path)
    pin = sha(path)
    recipe = SimpleNamespace(id=p.ARM, model="research", build=tiny)
    monkeypatch.setattr(p.frozen, "_validate", lambda path, root: (meta, pin, recipe))
    monkeypatch.setattr(p.frozen, "_gather", lambda item: [item] * 8)
    monkeypatch.setattr(p.frozen.dist, "barrier", lambda: None)
    device = torch.device("cpu")
    with p.latent_train.place_basis(device):
        loaded, identity = p.frozen.load(path, None, device, 0)
    assert identity["sha256"] == pin
    assert torch.equal(loaded.refiner.target_basis, m.refiner.target_basis)
    assert all(torch.equal(loaded.state_dict()[k], v) for k, v in m.state_dict().items())
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint digest"):
        p.frozen.load(path, None, device, 0)
