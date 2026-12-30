"""Only invented prompts. No model or tokenizer payload is needed by these tests."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmark_adapters.export import Encoder, prepare
from benchmark_adapters.render import Variant
from reference_audit import snapshot as s
from reference_audit.native import check_native_panel, checked_pair


def test_metadata_digest():
    row = s.load()
    assert row["state"] == "metadata-only"
    assert row["shard_bytes"] - row["tensor_bytes"] == 222952
    assert (
        row["projected_snapshot_sha256"]
        == "999fa1a051545fb9c2f04d2d93230e42146e7280aae45ab244b1885c96239518"
    )
    data = Path(s.__file__).with_name("encoding.json").read_bytes()
    assert (
        sha256(data).hexdigest()
        == "2befae9c2f26226b46bbc75afe97f05234b59e5cbfcc16671636a1200c695b91"
    )
    a = json.loads(data)
    assert not a["authorized"] and not a["weight_files_read"]
    assert a["tokenizers"]["reference"] == s.REFERENCE
    assert a["tokenizers"]["candidate"] == s.NEX
    assert a["tokenizers"]["verified_round_trips"] == 8


@pytest.mark.parametrize(
    "field", ["model", "state", "shard", "rev", "size", "duplicate", "metadata", "invented"]
)
def test_changed_ancestry(field):
    row = s.load()
    first, second, *_ = row["shards"]
    if field == "model":
        row["model"] = s.MODEL[:-5]
    if field == "rev":
        row["revision"] = "f" * 40
    if field == "state":
        row["state"] = "verified"
    if field == "shard":
        del row["shards"][first]
    if field == "size":
        row["shards"][first]["size"] += 1
    if field == "duplicate":
        row["shards"][first] = row["shards"][second]
    if field == "metadata":
        del row["metadata"]["config.json"]
    if field == "invented":
        row["projected_snapshot_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        s.validate(row)


def test_payload_check_requires_actual_bytes(tmp_path):
    name = "model-a.safetensors"
    data = b"a generated file"
    record = dict(shards={name: dict(size=len(data), sha256=sha256(data).hexdigest())})
    (tmp_path / s.INDEX).write_bytes(b"{}")
    with pytest.raises(ValueError, match="missing"):
        s.verify_shards(tmp_path, record)
    (tmp_path / name).write_bytes(data)
    s.verify_shards(tmp_path, record)
    (tmp_path / name).write_bytes(data.upper())
    with pytest.raises(ValueError, match="differs"):
        s.verify_shards(tmp_path, record)
    (tmp_path / name).write_bytes(data)
    (tmp_path / "generation_config.json").touch()
    with pytest.raises(ValueError, match="extra"):
        s.verify_shards(tmp_path, record)


def test_index_coverage():
    row = s.load()
    files = list(row["shards"])
    index = dict(
        weight_map={str(i): files[i % 14] for i in range(1811)},
        metadata=dict(total_size=row["tensor_bytes"]),
    )
    s.index_check(index, row)
    index["weight_map"]["1"] = "other.safetensors"
    with pytest.raises(ValueError):
        s.index_check(index, row)


class Artificial:
    def __init__(self, size):
        self.size = size

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return SimpleNamespace(ids=[42] * self.size)


def pair():
    v = Variant("gsm8k", "invented", "en", "c" * 64)
    rows = [
        (
            "made-up" + str(i),
            "unit" + str(i),
            {"problem": "count invented squares " + str(i)},
            ["empty"],
        )
        for i in range(2)
    ]

    def summary(tag, width, size, context):
        enc = Encoder(tag, Artificial(width), size, 248044, context)
        return prepare(v, rows, enc, requests=BytesIO(), targets=BytesIO())

    return {
        s.NEX: summary(s.NEX, 25, 248070, 524288),
        s.REFERENCE: summary(s.REFERENCE, 31, 248066, 262144),
    }


def intent():
    pin = dict(model=s.MODEL, checkpoint=s.load()["projected_snapshot_sha256"], revision=s.REVISION)
    return dict(track="base", reference=dict(tokenizer=s.REFERENCE, snapshot=pin))


def test_separate_lengths_same_display():
    records = pair()
    limits = check_native_panel(intent(), dict(exports=[records]))
    assert not limits["authorized"]
    assert limits["max_total_qwen"] - limits["max_total_nex"] == 6
    a, b = records.values()
    b.update(max_total=262144)
    assert checked_pair(a, b)[1] == 262144
    b.update(max_total=262145)
    with pytest.raises(ValueError, match="native"):
        checked_pair(a, b)


@pytest.mark.parametrize(
    "field,value",
    [
        ("text_vocab", 248320),
        ("text_vocab", 248070),
        ("eos", 1),
        ("eos", True),
        ("count", 3),
        ("clusters", True),
        ("context", 524288),
        ("export_sha256", "1" * 64),
        ("targets_sha256", "2" * 64),
        ("suite", "other"),
        ("tokenizer_sha256", s.NEX),
        ("state", "locked"),
        ("max_total", 524288),
    ],
)
def test_incompatible_receipts(field, value):
    a, b = pair().values()
    b[field] = value
    with pytest.raises(ValueError):
        checked_pair(a, b)


def test_reject_single_export_and_mixed_track():
    with pytest.raises(ValueError, match="missing tokenizer"):
        check_native_panel(intent(), dict(exports=[{s.NEX: pair()[s.NEX]}]))
    with pytest.raises(ValueError, match="wrong base"):
        check_native_panel(dict(intent(), track="post"), dict(exports=[pair()]))


def test_preflight_refuses_wrong_inputs_before_external_review(tmp_path):
    from reference_audit.native import preflight_native

    bogus = tmp_path / "text"
    bogus.write_bytes(b"invented tokenizer")
    args = dict(
        reference_dir=tmp_path,
        nex_tokenizer=bogus,
        registered=None,
        upstream=None,
        handoff=None,
        panel=dict(exports=[pair()]),
        locked=None,
        checkpoints=None,
        registry=None,
    )
    with pytest.raises(ValueError, match="different Nex"):
        preflight_native(intent(), **args)


def test_offline_preflight_composes_existing_checks(monkeypatch):
    import sys
    from reference_audit.native import preflight_native

    requests = []
    holder = intent()

    def review(a, **kw):
        assert a == holder and kw["locked"] == "expected" and kw["checkpoints"] == "independent"
        requests.append("original")
        return "locked-fixture"

    def snapshot(folder):
        requests.append("weights")
        return holder["reference"]["snapshot"]

    monkeypatch.setitem(
        sys.modules, "benchmark_review.preflight", SimpleNamespace(preflight=review)
    )
    monkeypatch.setattr(s, "checksum", lambda p: s.NEX)
    monkeypatch.setattr(s, "verified_base", snapshot)
    args = dict(
        reference_dir=None,
        nex_tokenizer=None,
        registered=None,
        upstream=None,
        handoff=None,
        panel=dict(exports=[pair()]),
        locked="expected",
        checkpoints="independent",
        registry=None,
    )
    assert preflight_native(holder, **args) == "locked-fixture"
    assert requests == ["original", "weights"]
    monkeypatch.setattr(s, "verified_base", lambda p: {})
    with pytest.raises(ValueError, match="wrong local"):
        preflight_native(holder, **args)


def test_incomplete_metadata_cannot_approve(tmp_path):
    with pytest.raises(ValueError, match="local file"):
        s.verified_base(tmp_path)
