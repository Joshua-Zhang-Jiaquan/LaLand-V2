"""Offline verification of each Qwen3.5-4B reference, separately pinned."""

import json
from pathlib import Path

from iterative.comparison import NATIVE, rope, check
from reference_audit import snapshot
from reference_audit.compare import profile

PRIMARY = "Qwen/Qwen3.5-4B"
BASE = PRIMARY + "-Base"
PIN = "867e169199c705165f162764fc9274d1217c2908477e702ba807742c3e0f6c46"


def manifest(model):
    path = Path(__file__).with_name("models.json")
    check(model in (PRIMARY, BASE) and snapshot.checksum(path) == PIN, "unregistered reference")
    return json.loads(path.read_bytes())[model]


def verify_metadata(folder, model):
    row = manifest(model)
    for name, info in row["metadata"].items():
        snapshot.verify_file(folder / name, info)
    snapshot.index_check(json.loads((folder / snapshot.INDEX).read_bytes()), row)
    cfg = json.loads((folder / "config.json").read_bytes())["text_config"]
    check(
        cfg["max_position_embeddings"] == NATIVE and cfg["rope_parameters"] == rope(NATIVE),
        "native context",
    )
    tokenizer, n = (
        (snapshot.NEX, snapshot.CANDIDATE)
        if model == PRIMARY
        else (snapshot.REFERENCE, snapshot.ASSIGNED)
    )
    profile(folder / "tokenizer.json", tokenizer, n)
    return row


def verify_snapshot(folder, model=PRIMARY):
    folder = Path(folder)
    row = verify_metadata(folder, model)
    snapshot.verify_shards(folder, row)
    return dict(
        model=model,
        revision=row["revision"],
        tokenizer=row["metadata"]["tokenizer.json"]["sha256"],
        checkpoint=snapshot.projected({**row["metadata"], **row["shards"]}),
    )
