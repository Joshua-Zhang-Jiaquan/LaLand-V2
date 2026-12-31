"""Matched development intervention. Score the same decoder with two posting policies."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

from cycle_four import campaign
from data import check, sha
from distant_sums import custody
from distant_sums.reader import load
from evaluation import linked
from evaluation.long_context import digest
from . import reader

STEPS = (2048, 4096, 6144, 8834)
METHODS = ("lexical", "direct46", "conditional")
FILES = ["bind.json"] + [f"document-{i:02d}.json" for i in range(32)]


def header(identity, expected):
    custody.validate(identity, expected, 16384)
    check(identity["cycle"] == 4 and identity["step"] in STEPS, "wrong training step")
    source = Path(__file__).parent
    return dict(
        policy=reader.VERSION,
        identity=identity,
        texts=linked.BINDINGS,
        precision="cpu-bf16",
        version=str(torch.__version__),
        fingerprint=digest(
            [
                campaign.identity("research"),
                *[
                    sha(source / name)
                    for name in ("reader.py", "lookup.py", "development.py")
                ],
                sha(linked.__file__),
            ]
        ),
    )


def snapshot(folder, receipt, writing):
    check(folder.is_dir() and not folder.is_symlink(), "private response directory")
    files = {p.name for p in folder.glob("*.json")}
    check(
        files == set(FILES[: len(files)]) and 1 <= len(files) <= len(FILES),
        "gapped document sequence",
    )
    check(writing or len(files) == len(FILES), "incomplete evaluation")
    chain = hashlib.sha256()
    records = [custody.consume(chain, folder / n) for n in FILES[: len(files)]]
    check(
        (writing and len(files) == 1 and receipt is None)
        or receipt == chain.hexdigest(),
        "document receipt mismatch",
    )
    return records, chain


def equivalent(one, two):
    # The assembled bank includes values, validity, linear background,
    # pointer bias, recent tokens and the same normalized proposal.
    def tensors(item):
        if isinstance(item, torch.Tensor):
            yield item
        else:
            for child in item:
                yield from tensors(child)

    check(
        all(torch.equal(x, y) for x, y in zip(tensors(one), tensors(two), strict=True)),
        "different bank for the same pages",
    )


def answer(net, prepared, route, seed, target, stale, required, secondary):
    stats = linked._score(net, prepared, seed, target, stale)
    stats["all_pages"] = int(set(required) <= set(route["pages"]))
    if secondary:
        stats["copy_off"] = linked._score(
            net, prepared, seed, target, stale, copy=False
        )
    return stats


def document(native, variant, meta, tokens, annotations):
    task = meta["task"]
    seed = 210000 + linked.LANGUAGES.index(meta["domain"]) * 10000 + meta["id"] * 100
    state = None
    cursor = 0
    stats = []
    for j, annotation in enumerate(annotations):
        a, b = annotation["answer"]
        # Earlier gold tokens form the common, unaltered prefix. The local
        # transition cannot change the next writer state or the lexical index.
        prefix = linked._tensor(native, tokens[None, cursor:a])
        state = native.commit(prefix, state)
        cursor = a
        old, route = linked._read(native, state, seed + j, "learned")
        new, rerouted = linked._read(variant, state, seed + j, "learned")
        changed = route["pages"] != rerouted["pages"]
        if changed:
            control, _ = linked._read(
                native, state, seed + j, "prefix_override", rerouted["pages"]
            )
            equivalent(control, new)
        else:
            equivalent(old, new)
        # Recover the provisional pair from the same clean history without
        # touching gold labels. Charge the duplicate search to validation.
        info = {}
        n = state.keys.size(1)
        proposed, _ = reader.lookup(
            None,
            torch.tensor([n], device=native.bos.device),
            n,
            state.index,
            state.copy_ids,
            1,
            diagnostics=info,
            text_vocab=native.cfg.text_vocab,
        )
        first = info["first_pass"][0, 0].tolist()
        check(proposed[0, 0, :2].tolist() == rerouted["pages"], "rerank mismatch")
        if first != route["pages"] and first != rerouted["pages"]:
            intermediate, reduced = linked._read(
                native, state, seed + j, "prefix_override", first
            )
        # Only the scorer sees offsets, required pages and answer tokens.
        target = linked._tensor(native, tokens[a:b])
        evidence = annotation["evidence"]
        keep = linked.required_pages(task, evidence)
        stale = (
            linked._tensor(native, tokens[evidence[0] + 8 : evidence[0] + 12])
            if task == "update"
            else None
        )
        args = (seed + j, target, stale, keep, task == "related")
        left = answer(native, old, route, *args)
        right = answer(variant, new, rerouted, *args) if changed else left
        if first == route["pages"]:
            mid = left
        elif first == rerouted["pages"]:
            mid = right
        else:
            mid = answer(native, intermediate, reduced, *args)
        stats.append(
            dict(
                tokens=b - a,
                changed=changed,
                reduced=first != route["pages"],
                redirected=first != rerouted["pages"],
                lexical=left,
                direct46=mid,
                conditional=right,
            )
        )
    return dict(meta=meta, scores=stats)


def validate(doc, meta, annotations):
    check(
        doc["meta"] == meta and len(doc["scores"]) == len(annotations) == 16,
        "wrong document",
    )
    for row, annotation in zip(doc["scores"], annotations, strict=True):
        a, b = annotation["answer"]
        check(row["tokens"] == b - a and type(row["changed"]) is bool, "wrong cut")
        for flag, left, right in (
            ("reduced", "lexical", "direct46"),
            ("redirected", "direct46", "conditional"),
        ):
            check(
                type(row[flag]) is bool and (row[flag] or row[left] == row[right]),
                "inconsistent direct path",
            )
        for k in METHODS:
            s = row[k]
            variants = [s, s["copy_off"]] if meta["task"] == "related" else [s]
            for z in variants:
                check(
                    all(
                        type(z[m]) is int and z[m] in (0, 1) for m in ("first", "exact")
                    )
                    and z["exact"] <= z["first"]
                    and all(
                        math.isfinite(z[m]) and z[m] >= 0
                        for m in ("first_nll", "causal_nll")
                    ),
                    "invalid response",
                )
            check(s["all_pages"] in (0, 1), "invalid support")
            if meta["task"] == "update":
                check(
                    s["stale"] in (0, 1) and s["stale"] + s["exact"] <= 1,
                    "invalid update",
                )
        check(
            row["changed"] or row["lexical"] == row["conditional"],
            "unmatched equal routes",
        )


def aggregate(docs, task):
    selected = sorted(
        (r for r in docs if r["meta"]["task"] == task),
        key=lambda r: (linked.LANGUAGES.index(r["meta"]["domain"]), r["meta"]["id"]),
    )
    check(
        [d["meta"]["domain"] for d in selected]
        == [lang for lang in linked.LANGUAGES for _ in range(4)],
        "unbalanced task",
    )
    rows = [r for d in selected for r in d["scores"]]
    sizes = np.array([r["tokens"] for r in rows]).reshape(8, 16)
    check(len(rows) == 128 and sizes.min() >= 3 and sizes.max() <= 4, "task coverage")
    rng = np.random.default_rng(42)
    draws = rng.integers(4, size=(10000, 2, 4))
    draws[:, 1] += 4
    draws = draws.reshape(10000, 8)
    fields = ["all_pages", "exact", "first", "causal_nll"]
    if task == "related":
        fields.extend(["copy_off_exact", "copy_off_causal_nll"])
    if task == "update":
        fields.append("stale")
    out = dict(
        queries=128,
        documents=8,
        tokens=int(sizes.sum()),
        changed=sum(r["changed"] for r in rows),
        reduced=sum(r["reduced"] for r in rows),
        redirected=sum(r["redirected"] for r in rows),
    )
    for name in fields:
        cost = name.endswith("nll")
        weights = sizes if cost else np.ones_like(sizes)
        counts = weights.sum(1)

        def values(row, k):
            return (
                row[k]["copy_off"][name[9:]]
                if name.startswith("copy_off_")
                else row[k][name]
            )

        original, direct, proposed = [
            np.array([values(r, k) for r in rows]).reshape(8, 16) for k in METHODS
        ]
        direction = -1 if cost or name == "stale" else 1
        delta = (proposed - original) * direction
        sums = (delta * weights).sum(1)
        estimates = sums[draws].sum(1) / counts[draws].sum(1)

        def contrast(a, b):
            margin = (b - a) * direction
            total = (margin * weights).sum(1)
            draws_gain = total[draws].sum(1) / counts[draws].sum(1)
            return dict(
                gain=float(total.sum() / counts.sum()),
                interval=np.quantile(draws_gain, [0.025, 0.975]).tolist(),
                wins=int((margin > 0).sum()),
                losses=int((margin < 0).sum()),
            )

        out[name] = dict(
            direct46=(
                float((direct * weights).sum() / weights.sum())
                if cost
                else int(direct.sum())
            ),
            reduction=contrast(original, direct),
            rerank=contrast(direct, proposed),
            lexical=(
                float((original * weights).sum() / weights.sum())
                if cost
                else int(original.sum())
            ),
            conditional=(
                float((proposed * weights).sum() / weights.sum())
                if cost
                else int(proposed.sum())
            ),
            gain=float(sums.sum() / counts.sum()),
            interval=np.quantile(estimates, [0.025, 0.975]).tolist(),
            wins=int((delta > 0).sum()),
            losses=int((delta < 0).sum()),
        )
    return out


@torch.inference_mode()
def evaluate(root, folder, expected, *, checkpoint=None, receipt=None):
    writing = checkpoint is not None
    if writing:
        native, identity = load(checkpoint, expected, 16384)
        variant = reader.view(native)
        info = header(identity, expected)
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not (folder / FILES[0]).exists():
            check(
                not folder.is_symlink()
                and not any(folder.iterdir())
                and receipt is None,
                "unexpected private files",
            )
            custody.emit(folder / FILES[0], info)
    prior, chain = snapshot(folder, receipt, writing)
    if not writing:
        info = header(prior[0]["identity"], expected)
    check(info == prior[0], "wrong code, payload or role")
    inventory = list(linked.documents(root, 0, 1))
    check(
        len(inventory) == 32
        and linked._commitment([r for r, _, _ in inventory]) == linked.BINDINGS,
        "wrong linked inventory",
    )
    records = []
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for i, (meta, tokens, annotations) in enumerate(inventory, 1):
            if i < len(prior):
                doc = prior[i]
            else:
                check(writing, "missing private document")
                doc = document(native, variant, meta, tokens, annotations)
            validate(doc, meta, annotations)
            if i >= len(prior):
                p = folder / FILES[i]
                custody.emit(p, doc)
                check(custody.consume(chain, p) == doc, "wrong document readback")
                print(
                    i,
                    "documents complete receipt=" + chain.hexdigest(),
                    file=sys.stderr,
                    flush=True,
                )
            records.append(doc)
    result = {t: aggregate(records, t) for t in linked.TASKS}
    check(sum(x["tokens"] for x in result.values()) == 1999, "wrong answer coverage")
    return dict(
        registration=info, split="development", receipt=chain.hexdigest(), tasks=result
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--expected", required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--receipt")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(
        json.dumps(
            evaluate(
                args.pilot,
                args.private,
                args.expected,
                checkpoint=args.checkpoint,
                receipt=args.receipt,
            ),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
