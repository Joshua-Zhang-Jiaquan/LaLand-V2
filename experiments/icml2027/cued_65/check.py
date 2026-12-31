"""Audit a frozen selector on a reciprocal prefix panel, including direct forwards."""

from pathlib import Path
import argparse
import json
import sys

import numpy as np
import torch

from bridge_probe import control
from contiguous_gate import coverage as contiguous
from cued_gate import coverage, lookup, reader
from donor_65 import run as parent
from donor_65.members import CROP, REMOTE, TARGET, require, sha, read
from window_gain import digest
from . import contrast


def support(x, pair):
    pages = x.view(-1, 16)
    first = x[-TARGET::32]
    return (pages[pair].reshape(8, 32) == first[:, None]).any(-1)


def resolve(x):
    """Independent prefix-only choices. No answer enters the query."""
    require(
        x.shape == (CROP,)
        and x.dtype == torch.long
        and x.device.type == "cpu"
        and ((x >= 0) & (x < 248070)).all(),
        "invalid history",
    )
    pos = torch.arange((CROP - TARGET) // 16, CROP // 16, 2)
    info = {}
    native, final = coverage.decide(x.int().view(1, -1, 16), pos, info)
    local = info["local_pair"]
    flags = torch.stack(
        [info[k][0] for k in ("redirected", "suffix_match", "long_match")], -1
    )
    require(
        native.shape == final.shape == local.shape == (1, 8, 2)
        and flags.shape == (8, 3),
        "bad rank",
    )
    for i, p in enumerate(pos.tolist()):
        prior = x[: p * 16].numpy()
        a, b, c, bits, redirect = coverage._reference(prior)
        require(
            all(
                tuple(t[0, i].tolist()) == q
                for t, q in zip((native, final, local), (a, b, c), strict=True)
            )
            and all(0 <= j < p - 1 for j in (*a, *b, *c))
            and flags[i].tolist() == [bool(redirect), bool(bits & 1), bool(bits & 2)],
            "reference selector disagrees",
        )
        remote = any(j < REMOTE // 16 for j in a)
        require(remote == bool(flags[i].any()), "nonexhaustive remote decision")
    audit = torch.stack(
        (support(x, local[0]), (native[0] != local[0]).any(-1), support(x, native[0]))
    )
    return flags.numpy(), audit.numpy(), final


@torch.inference_mode()
def direct(net, cued, doc, pair, prediction):
    x = doc[None]
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        state = net.commit(x[:, :-TARGET])
        selected, values, _ = parent.score.read(cued, x, state)
    require(torch.equal(selected, pair), "live addresses")
    require(
        np.array_equal(values.double().numpy(), prediction), "live probability mismatch"
    )


def source():
    return digest(
        [
            sha(Path(p))
            for p in (
                __file__,
                Path(__file__).with_name("DESIGN.md"),
                contrast.__file__,
                reader.__file__,
                lookup.__file__,
                coverage.__file__,
                contiguous.__file__,
                control.__file__,
                parent.score.__file__,
                coverage.base.History.read.__code__.co_filename,
                reader.base.__file__,
                contiguous._gate.__code__.co_filename,
            )
        ]
    )


def packet(root, pilot, private, report, expected):
    locked = read(report, expected)
    docs, labels, reference, checkpoint, pin = parent.inventory(root, pilot)
    archive, chain = parent.snapshot(private, locked["receipt"], True)
    require(
        len(archive) == 21
        and chain.hexdigest() == locked["receipt"]
        and parent.registration(pin) == archive[0] == locked["binding"],
        "different parent",
    )
    rows = [parent.unpack(i, r) for i, r in enumerate(archive[1:])]
    scores, flags = (np.concatenate(v) for v in zip(*rows, strict=True))
    require(
        parent.aggregate.analyze(scores, flags, labels, reference) == locked["results"]
        and locked["results"]["eligible_interpretation"],
        "failed parent replay",
    )
    return docs, checkpoint, pin, scores, flags


def review(**kwargs):
    docs, path, pin, scores, flags = packet(**kwargs)
    decisions = np.empty((40, 2, 8, 3), dtype=np.bool_)
    ready = []
    for i in range(40):
        for world in (0, 1):
            merged = np.concatenate((docs[i ^ world][:REMOTE], docs[i][REMOTE:]))
            doc = torch.from_numpy(merged.astype(np.int64))
            choice, audit, pair = resolve(doc)
            require(
                np.array_equal(audit, flags[i, [0, 1 + 2 * world, 2 + 2 * world]]),
                "changed archival evidence",
            )
            decisions[i, world] = choice
            if i in (0, 1, 20, 21):
                ready.append((i, world, doc, pair))
    mixed = contrast.reconstruction(scores, decisions[:, :, :, 0])
    model, identity = parent.load(path, pin, CROP)
    require(
        identity["arm"] == "F2" and identity["step"] == 8954 and identity["cycle"] == 4,
        "wrong reader",
    )
    variant = reader.view(model)
    for n, (i, world, doc, pair) in enumerate(ready, 1):
        direct(model, variant, doc, pair, mixed[i, world])
        print(n, "verified direct sequences", file=sys.stderr, flush=True)
    return dict(
        protocol="frozen-cue-transfer-65-v1",
        parent=kwargs["expected"],
        checkpoint=pin,
        source=source(),
        seed=42,
        step=8954,
        arm="F2",
        split="development",
        direct=len(ready),
        gate_digest=digest(decisions.tolist()),
        results=contrast.aggregate(scores, decisions),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for k in ("root", "pilot", "private", "report"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--expected", required=True)
    torch.set_num_threads(1)
    print(
        json.dumps(
            review(**vars(parser.parse_args())),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
