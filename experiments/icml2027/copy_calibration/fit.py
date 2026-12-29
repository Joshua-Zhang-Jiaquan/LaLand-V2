"""Pinned training data only. Fit, calibration and a separate out-of-fit audit."""

import argparse
from collections import Counter
import hashlib
import json
import sys
import data
import os
from pathlib import Path

import numpy as np
import torch

from bridge_probe import training as source
from chain_dev import mix
from chain_pointer import receipts
from chain_transfer import audit, gated_training as prior
from data import check, sha
from ops.controller import save
from . import gate

ROOT = Path(__file__).resolve().parent
FIT = source._RELEASES[0]
CAL = prior.EXTRA
OUT = source._RELEASES[2]
VERSION = "protected-ordinary-abstention-v1"
LENGTHS = (4096, 16384)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def identity():
    check(
        (FIT[0], CAL[0], OUT[0]) == ("screen", "part-02561", "part-04609")
        and mix.BETA == 0.5
        and mix.ACTIVE == 4
        and torch.get_num_threads() == 1,
        "wrong protocol",
    )
    packages = ("bridge_probe", "chain_dev", "chain_transfer", "chain_pointer")
    paths = [p for k in packages for p in (ROOT.parent / k).glob("*.py")]
    paths.extend(
        [
            ROOT / "__init__.py",
            ROOT / "gate.py",
            ROOT / "fit.py",
            ROOT / "DESIGN.md",
            ROOT.parent / "ops/controller.py",
        ]
    )
    data_source = ROOT.parents[1] / "hl-block200/data.py"
    check(Path(data.__file__).resolve() == data_source, "unexpected data loader")
    origins = {p.resolve() for p in paths}
    for key, module in tuple(sys.modules.items()):
        if module is not None and (
            key.split(".", 1)[0] in packages
            and "tests" not in key.split(".")
            or key in ("ops.controller", "copy_calibration.gate", "copy_calibration.fit")
        ):
            check(Path(module.__file__).resolve() in origins, "unapproved training module")
    check(Path(__file__).resolve() == ROOT / "fit.py", "wrong entry point")
    return dict(
        data_sha256=sha(data_source),
        version=VERSION,
        source=digest({str(p.relative_to(ROOT.parent)): sha(p) for p in paths}),
        design=sha(ROOT / "DESIGN.md"),
        training_manifests=[t[2] for t in (FIT, CAL, OUT)],
        weights_sha256=receipts.STATE,
        selector=audit.ARTIFACT,
        torch=str(torch.__version__),
        numpy=np.__version__,
        scale=gate.SCALE,
        rank=gate.RANK,
        device="cpu",
    )


def plain(root, packet, lengths):
    check(
        (packet == FIT and lengths == (16384,)) or (packet in (CAL, OUT) and lengths == LENGTHS),
        "invalid natural packet",
    )
    name, _, pin = packet
    spec = source._manifest(root, name, pin)
    path = root / name
    rows = json.loads(source._verified(path / "rows.json", spec["rows"]))
    check(
        len(rows) == 4096 and Counter(row["task"] for row in rows) == spec["tasks"],
        "task inventory",
    )
    tokens = source._tokens(path / "tokens.u32", spec["tokens"])
    count = 0
    batch = []
    for i, row in enumerate(rows):
        if row["task"] != "plain":
            continue
        check(not row["answers"] and int(tokens[i].max()) < 248070, "unexpected plain row")
        for length in lengths:
            items, _ = mix.language_pairs(tokens[i, -length:])
            check(len(items) == 8, "invalid natural prefix count")
            batch.extend(items)
        count += 1
        if count % 16 == 0:
            yield batch
            batch = []
    check(not batch and count == 3072, "missing natural documents")


def linked(root, packet, reader):
    check(packet in (FIT, OUT), "invalid linked packet")
    for batch in prior.packets(root, packet):
        items = [r[0]["protected"] for r in batch]
        obs = gate.observe(reader, items)
        gold = torch.as_tensor(np.stack([r[1] for r in batch]))
        correct = prior.correct(obs.top, gold)
        yield obs, correct, [r[2] for r in batch]


def features(root, reader):
    x = []
    y = []
    counts = Counter()
    for obs, right, _ in linked(root, FIT, reader):
        good = gate.checked(obs.features, obs.top)
        x.append(obs.features[good])
        y.append(right[good])
        counts["linked"] += len(good)
        counts["linked_complete"] += int(good.sum())
        counts["positive"] += int((right & good).sum())
    for batch in plain(root, FIT, (16384,)):
        obs = gate.observe(reader, batch)
        good = gate.checked(obs.features, obs.top)
        x.append(obs.features[good])
        y.append(torch.zeros_like(good[good]))
        counts["plain"] += len(good)
        counts["plain_complete"] += int(good.sum())
    check(counts["linked"] == 16384 and counts["plain"] == 24576, "incomplete training set")
    return torch.cat(x), torch.cat(y), dict(counts)


def ordinary_scores(root, packet, reader, weights):
    values = [
        gate.scores(gate.observe(reader, batch), weights) for batch in plain(root, packet, LENGTHS)
    ]
    check(sum(v.numel() for v in values) == 49152, "invalid natural inventory")
    return torch.cat(values).reshape(3072, 2, 8)


def stats(values, cutoff):
    check(values.shape == (3072, 2, 8), "wrong document inventory")
    active = values > cutoff
    return dict(
        documents=3072,
        active_documents=int(active.flatten(1).any(-1).sum()),
        by_length={
            str(length): dict(
                blocks=24576,
                active_blocks=int(active[:, j].sum()),
                active_documents=int(active[:, j].any(-1).sum()),
                complete=int((values[:, j] > gate.FLOOR).sum()),
            )
            for j, length in enumerate(LENGTHS)
        },
    )


def learn(root, reader, source_id):
    x, y, fit = features(root, reader)
    w = gate.coefficients(x, y)
    print("fit complete", len(y), flush=True)
    panel = ordinary_scores(root, CAL, reader, w)
    cutoff = gate.threshold(panel)
    # Check the strict rank via independent integer maxima and sorting.
    maxima = [max(max(row) for row in doc) for doc in panel.tolist()]
    check(cutoff == max(0, sorted(maxima, reverse=True)[2]), "calibration rank mismatch")
    info = stats(panel, cutoff)
    check(sum(v > cutoff for v in maxima) == info["active_documents"], "activation count mismatch")
    check(info["active_documents"] <= 2, "calibration budget")
    return dict(provenance=source_id, fit=fit, weights=w, threshold=cutoff, calibration=info)


def validate(state):
    """Check inventory and feasibility separately from external pin custody."""
    check(
        type(state) is dict
        and set(state) == {"provenance", "fit", "weights", "threshold", "calibration"}
        and digest(state["provenance"]) == digest(identity()),
        "training protocol changed",
    )
    fit = state["fit"]
    check(
        type(fit) is dict
        and set(fit) == {"linked", "plain", "linked_complete", "plain_complete", "positive"}
        and all(type(v) is int for v in fit.values())
        and fit["linked"] == 16384
        and fit["plain"] == 24576
        and 0 < fit["positive"] <= fit["linked_complete"] <= fit["linked"]
        and 0 < fit["plain_complete"] <= fit["plain"],
        "invalid fit inventory",
    )
    weights = state["weights"]
    threshold = state["threshold"]
    check(
        type(weights) is list
        and len(weights) == gate.DIM + 1
        and all(type(w) is int and abs(w) <= 10000 * gate.SCALE for w in weights)
        and any(weights)
        and type(threshold) is int
        and 0 <= threshold < 2**60
        and threshold
        <= max(0, weights[0] + 16 * sum(max(0, w) for w in weights[1:-1]) + max(0, weights[-1])),
        "invalid fitted decision",
    )
    info = state["calibration"]
    check(
        type(info) is dict
        and set(info) == {"documents", "active_documents", "by_length"}
        and type(info["documents"]) is int
        and info["documents"] == 3072
        and type(info["active_documents"]) is int
        and 0 <= info["active_documents"] < gate.RANK
        and type(info["by_length"]) is dict
        and set(info["by_length"]) == set(map(str, LENGTHS)),
        "invalid calibration inventory",
    )
    low = weights[0] + 16 * sum(min(0, w) for w in weights[1:-1]) + min(0, weights[-1])
    high = weights[0] + 16 * sum(max(0, w) for w in weights[1:-1]) + max(0, weights[-1])
    active = complete = 0
    for item in info["by_length"].values():
        check(
            type(item) is dict
            and set(item) == {"blocks", "complete", "active_blocks", "active_documents"}
            and all(type(x) is int for x in item.values())
            and item["blocks"] == 24576
            and 0 <= item["active_documents"] <= info["active_documents"]
            and item["active_documents"] <= item["active_blocks"] <= 8 * item["active_documents"]
            and item["active_blocks"] <= item["complete"] <= item["blocks"],
            "invalid calibration counts",
        )
        check(
            (low <= threshold or item["active_blocks"] == item["complete"])
            and (high > threshold or item["active_blocks"] == 0),
            "infeasible calibration decision",
        )
        active += item["active_documents"]
        complete += item["complete"]
    check(threshold == 0 or complete >= gate.RANK, "insufficient proposals for positive threshold")
    check(active >= info["active_documents"], "invalid union of active documents")
    return state


def load(path, pin):
    check(path.resolve() == path and path.is_file(), "invalid fit file")
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == pin, "unapproved gate")
    state = json.loads(raw)
    check(
        (json.dumps(state, sort_keys=True, indent=2, allow_nan=False) + "\n").encode() == raw,
        "malformed fit encoding",
    )
    return validate(state)


def audit_training(root, reader, state, pin):
    w, t = state["weights"], state["threshold"]
    totals = {k: Counter() for k in source._TASKS}
    for obs, right, tasks in linked(root, OUT, reader):
        decisions = gate.decide(obs, w, t)
        complete = gate.checked(obs.features, obs.top)
        for task, r, kept, all_slots in zip(
            tasks, right.tolist(), decisions.tolist(), complete.tolist(), strict=True
        ):
            totals[task].update(
                requests=1,
                complete=int(all_slots),
                correct=int(r),
                accepted=int(kept),
                accepted_correct=int(kept and r),
            )
    check(sum(r["requests"] for r in totals.values()) == 16384, "linked audit count")
    print("linked audit complete", flush=True)
    natural = stats(ordinary_scores(root, OUT, reader, w), t)
    return dict(
        provenance=state["provenance"],
        gate=pin,
        fit=state["fit"],
        calibration=state["calibration"],
        split="training",
        linked=totals,
        natural=natural,
    )


def exclusive(path, value):
    check(
        path.resolve() == path
        and not path.is_relative_to(ROOT.parents[2])
        and not path.exists()
        and path.parent.is_dir()
        and not path.is_symlink(),
        "new private output outside repository required",
    )
    save(path, value, exclusive=True)
    check(json.loads(path.read_bytes()) == value, "output changed")
    return sha(path)


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("mode", choices=("fit", "audit"))
    for flag in ("data", "selector", "out"):
        cli.add_argument("--" + flag, type=Path, required=True)
    cli.add_argument("--model", type=Path)
    cli.add_argument("--sha256")
    cli.add_argument("--source", required=True)
    args = cli.parse_args()
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    root = source._root(args.data)
    source_id = identity()
    check(digest(source_id) == args.source, "unexpected training implementation")
    reader = mix.Frozen(args.selector)
    with torch.no_grad():
        if args.mode == "fit":
            check(args.model is None and args.sha256 is None, "fit from scratch only")
            value = validate(learn(root, reader, source_id))
        else:
            check(args.model is not None and args.sha256 is not None, "reviewed fit required")
            value = audit_training(root, reader, load(args.model, args.sha256), args.sha256)
    check(source_id == identity(), "training implementation changed")
    print(args.mode, "commitment", exclusive(args.out, value), flush=True)


if __name__ == "__main__":
    main()
