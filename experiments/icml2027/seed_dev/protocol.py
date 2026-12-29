"""Verify the original S24 training and development receipts. No checkpoint search."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import torch

import architecture
from analysis_dev import linked_delta
from campaign import matrix
from data import check, sha
from evaluation import development as dev, lexical, linked, score_checkpoint as frozen
from evaluation.long_context import digest, is_hash
from ops import latent_train, report
from training import config

VERSION = "s24-development-seed-replay-v1"
ARM = "s24-latent-persistent-s42"
ORIGIN = "ebdcad00e9cfa5adfda921433c6fbeea4f4de9b0331c2f70b8ae236fec4689d0"
PAYLOAD = "03e632bba99bb0ea70c31db5d57fa6c1a504a58e439230359cb0aace443c3990"
TRAINER = "cab00d6abf8a36d68f363c7fb88fcfd3af318cee89cc9075df4c6f1df498d284"
PARAMETERS = 200301025
SPAN = 16384
WORLD = 8
POSITIONS = 268435456


def observer_id():
    check(config.identity("research") == TRAINER, "changed S24 model or trainer sources")
    files = {p.name: sha(p) for p in Path(__file__).parent.glob("*.py")}
    for module in (matrix, report, latent_train, lexical, linked_delta):
        files[module.__name__] = sha(module.__file__)
    return digest(dict(files=files, scorer=frozen.source_id(), trainer=TRAINER))


def spec():
    label = "24-latent-persistent"
    return matrix.experiment(label, matrix.catalog("17-lexical")[label], "a1r1-w5")


def registration():
    # Matches ops.controller.save of the canonical training spec.
    buf = json.dumps(spec(), sort_keys=True, indent=2, allow_nan=False) + "\n"
    return hashlib.sha256(buf.encode()).hexdigest()


def pinned_json(path, pin):
    def unique(rows):
        check(len(dict(rows)) == len(rows), "duplicate receipt field")
        return dict(rows)

    raw = path.read_bytes()
    check(is_hash(pin) and hashlib.sha256(raw).hexdigest() == pin, "changed receipt bytes")
    record = json.loads(raw, object_pairs_hook=unique)
    check(type(record) is dict, "receipt object required")
    digest(record)  # reject non-finite constants
    return record


def validate(side, summary, checkpoint_sha):
    receipt = summary["receipt"]
    expected = config.Recipe(**spec()["config"]).fixed()
    cfg = architecture.preset(**expected["architecture"])
    check(
        is_hash(checkpoint_sha)
        and checkpoint_sha == side["sha256"] == summary["checkpoint"]
        and side["source"] == summary["source"] == TRAINER == config.identity("research")
        and side["release_sha256"] == receipt["release"] == PAYLOAD
        and receipt["commit"] == ORIGIN
        and receipt["spec"] == registration()
        and receipt["id"] == ARM
        and side["recipe"] == summary["recipe"] == expected
        and side["config"] == asdict(cfg)
        and side.get("split", "development") == summary["split"] == "development"
        and summary["status"] == "complete"
        and summary["params"] == PARAMETERS
        and summary["step"] == side["step"] == 512
        and summary["positions"] == side["tokens"] == POSITIONS
        and summary["world"] == side["world"] == WORLD
        and summary["seed"] == side["seed"] == 42
        and side["inventory"] == config.INVENTORY
        and side["long_dev"] == config.LONG_DEV
        and side["screen"] == frozen.diagnose.SCREEN
        and side["annotations"] is None,
        "unverified S24 step-512 training identity",
    )
    last = summary["intervals"][-1]
    target = last["development"]
    check(
        last["last"] == 512
        and last["positions"] == POSITIONS
        and target["span"] == SPAN
        and target["split"] == "development"
        and target["protocol"] == dev.VERSION
        and target["world"] == WORLD
        and target["decoder"] == "diffusion"
        and target["region_metric"] == lexical.REGION["lexical"]
        and target["linked"]["decoder"] == "diffusion"
        and target["linked"]["region_metric"] == lexical.REGION["lexical"]
        and target["retrieve"] is True
        and target["linked"]["oracle"] is False
        and target["linked"]["head_off"] is False,
        "wrong development receipt",
    )
    return target


def inputs(args):
    check(
        args.checkpoint.name == "step-000512.pt"
        and args.checkpoint.is_file()
        and args.report.name == ARM + ".json"
        and all(is_hash(pin) for pin in (args.sha256, args.report_sha256, args.dev_sha256)),
        "expected pinned S24 checkpoint and report",
    )
    side_file = args.checkpoint.with_suffix(".json")
    side_pin = sha(side_file)
    side = pinned_json(side_file, side_pin)
    summary = pinned_json(args.report, args.report_sha256)
    target = validate(side, summary, args.sha256)
    raw = pinned_json(args.checkpoint.with_name("dev-512.json"), args.dev_sha256)
    check(
        raw["hours"] == side["hours"] and report.causal_development(raw, "research") == target,
        "development receipt does not reconcile",
    )
    return side_pin, raw


def load(args, rank, side_pin):
    """Use exactly the same construction device as the one-use S24 training adapter."""
    device = torch.device("cuda", rank)
    with latent_train.place_basis(device):
        model, ident = frozen.load(args.checkpoint, args.data, device, rank)
    check(
        ident["arm"] == ARM
        and ident["sha256"] == args.sha256
        and ident["source"] == TRAINER
        and ident["step"] == 512
        and ident["positions"] == POSITIONS
        and ident["parameters"] == PARAMETERS
        and ident["seed"] == 42
        and model.bos.device == device
        and model.refiner.target_basis.device == device
        and not model.training
        and sha(args.checkpoint.with_suffix(".json")) == side_pin,
        "loader identity changed",
    )
    return model
