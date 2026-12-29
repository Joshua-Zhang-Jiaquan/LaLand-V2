"""Pinned live-route score extraction, including paused points without a normal evaluation."""

import hashlib
import math
from pathlib import Path

import torch

from data import PANEL, TOKENIZER, check
from evaluate import DOMAINS
from evaluation import controls, development as dev, linked
from evaluation.long_context import digest, is_hash
from .clocks import positive


def source_id():
    paths = (Path(__file__), Path(dev.__file__), Path(controls.__file__), Path(linked.__file__))
    return digest({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})


def scores(report, *, family, decoder, training=False):
    """Extract only the deployed 16K causal score and the single-key net exact counts."""
    check(
        report["protocol"] == dev.VERSION
        and report["split"] == "development"
        and report["panel"] == PANEL
        and report["tokenizer"] == TOKENIZER
        and report["world"] == 8
        and report["decoder"] == decoder
        and report.get("family") == family
        and report["span"] == 16384
        and report["retrieve"] is True
        and not report.get("oracle")
        and not report.get("head_off")
        and set(report["domains"]) == set(DOMAINS),
        "wrong development panel or scoring mode",
    )
    nll = {}
    net = {}
    for d in DOMAINS:
        values = report["domains"][d]
        check(
            positive(values["long"]["nll"])
            and positive(values["short"]["nll"])
            and not any(k.startswith("head_off") for k in values["long"]),
            "invalid deployed causal score",
        )
        nll[d] = values["long"]["nll"]
        if d in DOMAINS[:2]:
            check(
                all(type(values[k]) is int and 0 <= values[k] <= 20 for k in ("exact", "removed"))
                and type(values["net"]) is int
                and values["net"] == values["exact"] - values["removed"],
                "invalid net exact",
            )
            net[d] = values["net"]
    check(
        math.isclose(sum(nll.values()) / 4, report["causal"], rel_tol=1e-10)
        and report["causal"] == report["metrics"]["long"]["nll"],
        "unbalanced domain aggregate",
    )
    point = dict(nll=nll, net=net)
    if training:
        link = report["linked"]
        check(
            link["oracle"] is False
            and not link.get("head_off")
            and link["protocol"] == linked.VERSION
            and link["bindings"] == linked.BINDINGS
            and link["split"] == "development"
            and link["panel"] == PANEL
            and link["tokenizer"] == TOKENIZER
            and link["world"] == 8
            and link["decoder"] == decoder
            and link["overall"]["queries"] == 512
            and link["overall"]["tokens"] == 1999,
            "unmatched linked inventory",
        )
        point["linked_causal"] = link["overall"]["learned"]["causal_nll"]
        check(positive(point["linked_causal"]), "invalid linked score")
    return point


@torch.inference_mode()
def shard(model, root, rank, *, checkpoint):
    """Use on eight authorized ranks with the caller's verified frozen model and dev root."""
    device = model.bos.device
    check(
        not model.training
        and device.type == "cuda"
        and "H100" in torch.cuda.get_device_name(device)
        and torch.cuda.is_bf16_supported()
        and is_hash(checkpoint)
        and type(rank) is int
        and 0 <= rank < 8,
        "invalid rescore worker",
    )
    api = controls if hasattr(model.cfg, "family") else dev
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        part = api.evaluate(model, root, rank, 8, 16384, retrieve=True)
    return dict(checkpoint=checkpoint, observer=source_id(), part=part)


def aggregate(shards, *, checkpoint):
    """Keep the private per-document records in memory only."""
    check(
        len(shards) == 8
        and is_hash(checkpoint)
        and all(r["checkpoint"] == checkpoint and r["observer"] == source_id() for r in shards),
        "nonmatching worker receipts",
    )
    api = controls if "family" in shards[0]["part"] else dev
    result = api.aggregate([r["part"] for r in shards])
    for k in ("rows", "trials", "constructed"):
        result.pop(k)
    scores(result, family=result.get("family"), decoder=result["decoder"])
    return dict(checkpoint=checkpoint, observer=source_id(), development=result)
