"""Bind an independently pinned public screen to its retained embedding table."""

from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re

SCREENS = Path(__file__).resolve().parents[3] / "results/icml2027/screens"
SLOTS = {37: ("sparse", 10), 38: ("hybrid", 8)}
SOURCE = "1c52153591857888b0c87a7e86747c52c2a87a501678bf6bb96c92affdbec0f9"
COMMIT = "a721636ed5018f4b4cc0f0948eca92cb01b973627ea12e20de39f6c81243f802"
RELEASE = "06ca946929110acb26b94843ac9e5b1354330afc3a11aab657c4ac9ad7559256"
# The public matched screen inventory binds the same four bundles for every run.
BUNDLES = {
    "screen": "2c98e65cd02fa7174fc21e00255d01bc30a4d43f99651aaffca6d3c1df68abf1",
    "part-00129": "5538bdf4b2f9c67a06e788daee9c76e9c350e297dca41058a56fa943d09f3171",
    "part-00257": "41920f76bceeb087fade518cd5e2677acea5db774b2a7e3a34dcc025005e00f1",
    "part-00385": "59dc7b3bfc015a23bf1884f5f8eb2b92777afc498e564e000bb655a4e8e4e7b3",
}
LANGUAGES = ("english", "chinese")
FIELDS = dict(
    candidates="candidate_hit", shortlist="shortlist_hit", selected="hit", regions="region_hit"
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _encoded(item):
    return (json.dumps(item, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _expect(record, **expected):
    require(
        all(k in record and _encoded(record[k]) == _encoded(v) for k, v in expected.items()),
        "wrong control or development identity",
    )


def recipe(slot):
    family, keep = SLOTS[slot]
    return dict(
        id=f"s{slot}-{family}-s42",
        seed=42,
        model="controls",
        architecture=dict(size="200m", family=family, decoder="ar"),
        answer_norm=True,
        answer_weight=0.05,
        router_norm=True,
        router_weight=0.0,
        state_weight=0.0,
        policy=[keep, 1024, 65],
        pin_steps=[128, 512],
        pin_hours=[1.0],
        stream={},
        teacher_sha256=None,
    )


def report(slot, raw, expected, panel, tokenizer):
    require(sha256(raw).hexdigest() == expected, "public report digest mismatch")
    record = json.loads(raw)
    cfg = recipe(slot)
    family = SLOTS[slot][0]
    params = 199675520 + (28 * 640 if family == "hybrid" else 0)
    _expect(
        record,
        source=SOURCE,
        recipe=cfg,
        step=512,
        positions=268435456,
        seed=42,
        world=8,
        status="complete",
        split="development",
        params=params,
        trainable=params,
        teacher_params=0,
    )
    require(re.fullmatch("[0-9a-f]{64}", record["checkpoint"]), "invalid checkpoint digest")
    requested = {k: v for k, v in cfg.items() if k not in ("stream", "teacher_sha256")}
    spec = dict(
        config=dict(requested, steps=512), id=cfg["id"], phase="screen", kind="train", minutes=75
    )
    _expect(
        record["receipt"],
        commit=COMMIT,
        release=RELEASE,
        id=cfg["id"],
        spec=sha256(_encoded(spec)).hexdigest(),
    )
    end = record["intervals"][-1]
    _expect(end, last=512, positions=268435456)
    dev = end["development"]
    _expect(
        dev,
        family=family,
        protocol="causal-prefix-v1",
        world=8,
        decoder="ar",
        retrieve=True,
        split="development",
        routing_available=True,
        panel=panel,
        tokenizer=tokenizer,
        span=16384,
        region_metric="shortlist_induced_top4",
    )
    _expect(dev["linked"], oracle=False)
    hits = {}
    for language in LANGUAGES:
        row = {k: dev["domains"][language][field] for k, field in FIELDS.items()}
        require(
            all(type(x) is int and 0 <= x <= 20 for x in row.values())
            and row["selected"] <= row["shortlist"] <= row["candidates"],
            "bad public counts",
        )
        hits[language] = row
    return record, hits


def metadata(record, side, cfg, inventory, long_dev):
    (profile,) = record["profiles"]
    _expect(
        side,
        sha256=record["checkpoint"],
        step=512,
        tokens=268435456,
        world=8,
        seed=42,
        source=SOURCE,
        release_sha256=RELEASE,
        annotations=None,
        inventory=inventory,
        long_dev=long_dev,
        screen=BUNDLES["screen"],
        data=BUNDLES,
        recipe=record["recipe"],
        config=cfg,
        replays={"0": profile["replay"]},
    )
    require(0 < side["hours"] <= record["trainer_gpu_hours"] < math.inf, "wrong trainer clock")
    return {k: v for k, v in side.items() if k != "sha256"}


def load(slot, expected, checkpoint):
    import torch
    import controls
    from data import PANEL, TOKENIZER, sha
    from training import config

    require(config.identity("controls") == SOURCE, "unrecognized trainer or routing sources")
    public = SCREENS / (recipe(slot)["id"] + ".json")
    side = checkpoint.with_suffix(".json")
    require(
        checkpoint.name == "step-000512.pt"
        and all(p.is_file() and not p.is_symlink() for p in (public, checkpoint, side)),
        "expected frozen inputs",
    )
    r, hits = report(slot, public.read_bytes(), expected, PANEL, TOKENIZER)
    cfg = controls.preset(**r["recipe"]["architecture"])
    meta = metadata(
        r, json.loads(side.read_bytes()), asdict(cfg), config.INVENTORY, config.LONG_DEV
    )
    require(sha(checkpoint) == r["checkpoint"], "checkpoint digest mismatch")
    raw = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    require(raw["meta"] == meta, "embedded metadata mismatch")
    table = raw["model"]["table.weight"]
    del raw
    require(
        table.dtype == torch.float32
        and table.device.type == "cpu"
        and table.shape == (cfg.vocab_size, cfg.embed_width)
        and table.is_contiguous(),
        "wrong embedding table",
    )
    return table, cfg, hits, r["checkpoint"]
