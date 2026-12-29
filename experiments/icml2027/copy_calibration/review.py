"""Apply a previously frozen abstention decision to verified CPU observations only."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from chain_dev import language, mix
from chain_transfer import audit as independent, selector
from data import check, sha
from shared_dev import audit, protocol as p, summary
from . import effects, fit, gate


def pinned(path, pin):
    check(path.resolve() == path and path.is_file(), "missing authenticated input")
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == pin, "unapproved aggregate")
    return json.loads(raw)


def models(first, repeat, approved):
    check(not first.samefile(repeat), "need separately fitted artifacts")
    a = fit.load(first, approved)
    b = fit.load(repeat, approved)
    check(a == b and first.read_bytes() == repeat.read_bytes(), "independent fit did not reproduce")
    return a


class Recorder:
    """Record block decisions inside the verification of each original protected address."""

    def __init__(self, frozen, state):
        self.reader = frozen
        self.w = state["weights"]
        self.threshold = state["threshold"]
        self.traces = []

    def address(self, items):
        pair = mix.collect(items)
        x = selector.features(pair).long()
        alt = independent.independent_features(pair)
        check(np.array_equal(x.numpy(), alt), "address feature mismatch")
        mass, top, use = self.reader.address(items)
        keep = gate.decide(gate.Observations(x, top), self.w, self.threshold)
        # Independent Python integer sums and comparison. No candidate labels here.
        expected = [
            all(i >= 0 for i in ids)
            and self.w[0] + sum(int(v) * c for v, c in zip(row, self.w[1:], strict=True))
            > self.threshold
            for row, ids in zip(alt, top.tolist(), strict=True)
        ]
        check(keep.tolist() == expected, "integer score replay changed")
        self.traces.append((mass, top, use, keep))
        return mass, top, use


def switches(traces):
    check(len(traces) == 752 and all(t[-1].shape == (1,) for t in traces), "wrong generation count")
    return [bool(keep.item()) for _, _, _, keep in traces]


def natural(root, lexical, protected, traces):
    records = {str(cap): [] for cap in p.SIZES}
    check(len(traces) == 256, "natural observation count")
    stream = iter(traces)
    # Labels enter here, after scoring and independently verifying all gate decisions.
    for label, (docs, d, j) in p.inputs(root, "text"):
        check(label == "text" and len(docs) == 2, "natural inputs")
        gold = torch.from_numpy(docs[:, -256:].astype(np.int64)).reshape(-1, 32)[:, :4]
        for n in map(str, p.SIZES):
            mass, top, use, keep = next(stream)
            total, matched = mass.total(), mass.matched(gold)
            check(keep.shape == (16,) and len(records[n]) == 64 * d + j, "misordered natural trace")
            for row in range(2):
                k = 64 * d + j + row
                at = slice(row * 8, (row + 1) * 8)
                args = [v[at].numpy() for v in (total, matched, top, gold, use, keep)]
                records[n].append(effects.document(lexical[n][k], protected[n][k], *args))
    check(next(stream, None) is None, "unused decisions")
    return effects.natural(records)


def read_panel(root, reader, state, paired, packets):
    kind = paired["family"]
    check(
        kind in p.KINDS
        and paired["protocol"] == p.VERSION
        and paired["split"] == "development"
        and paired["device"] == "cpu"
        and paired["scheduled_training"] is False
        and paired["exploratory"] is True
        and paired["draws"] == language.DRAWS
        and paired["bootstrap_seed"] == language.SEED
        and set(packets) == set(p.ROUTES),
        "invalid paired experiment",
    )
    data = {}
    observation = Recorder(reader, state)
    for route in p.ROUTES:
        info = paired["runs"][route]
        code = p.identity(kind, route)
        check(
            p.digest(code) == info["source_sha256"] and code["software"] == paired["source"],
            "changed shared reader",
        )
        rows, elapsed = p.open_packet(packets[route], code, info["receipt"])
        validate = audit.query_packet if kind == "generation" else audit.text_packet
        scorer = observation if route == "protected" else reader
        data[route], cost = validate(rows, root, scorer, route)
        check(
            elapsed == info["wall_seconds"] and p.digest(cost) == p.digest(paired["work"][route]),
            "changed resource record",
        )
    args = (data["native"], data["protected"])
    joint = summary.generation if kind == "generation" else summary.natural
    check(p.digest(joint(*args)) == p.digest(paired["results"]), "different original result")
    if kind == "generation":
        return effects.generation(*args, switches(observation.traces))
    return natural(root, *args, observation.traces)


def reviewer():
    files = (
        "copy_calibration/effects.py",
        "copy_calibration/review.py",
        "shared_dev/audit.py",
        "shared_dev/summary.py",
        "shared_dev/protocol.py",
        "selector_stability/answers.py",
        "selector_stability/bounds.py",
        "selector_stability/text.py",
    )
    return p.digest({f: sha(fit.ROOT.parent / f) for f in files})


def reviewed(args):
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU replay only")
    training = pinned(args.training, args.training_sha256)
    check(
        training["split"] == "training" and training["provenance"] == fit.identity(),
        "unreviewed training audit",
    )
    state = models(args.first, args.repeat, training["gate"])
    check(
        training["fit"] == state["fit"] and training["calibration"] == state["calibration"],
        "gate differs from training audit",
    )
    paired = pinned(args.paired, args.paired_sha256)
    observer = reviewer()
    packets = {name: getattr(args, name) for name in p.ROUTES}
    with torch.inference_mode():
        result = read_panel(args.data, mix.Frozen(args.selector), state, paired, packets)
    check(observer == reviewer() and state["provenance"] == fit.identity(), "source drift")
    return dict(
        split="development",
        exploratory=True,
        eligible_for_nomination=False,
        family=paired["family"],
        paired_sha256=args.paired_sha256,
        training_sha256=args.training_sha256,
        gate=training["gate"],
        review=observer,
        draws=language.DRAWS,
        seed=language.SEED,
        results=result,
    )


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("data", "selector", "first", "repeat", "training", "paired", "out", *p.ROUTES):
        cli.add_argument("--" + name, type=Path, required=True)
    for name in ("paired", "training"):
        cli.add_argument("--" + name + "-sha256", required=True)
    args = cli.parse_args()
    check(
        all(
            not args.out.resolve().is_relative_to(folder.resolve())
            for folder in (args.data, args.native, args.protected)
        ),
        "keep inputs immutable",
    )
    result = reviewed(args)
    print(result["family"], fit.exclusive(args.out, result))


if __name__ == "__main__":
    main()
