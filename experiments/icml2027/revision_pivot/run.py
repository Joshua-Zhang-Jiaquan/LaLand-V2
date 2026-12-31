"""Blind canonical reads on relocated revision pages, with paired prompt controls."""

import argparse
import json
from pathlib import Path
import sys

import torch

from bridge_probe import control, index
from data import check, sha
from distant_sums import custody
from distant_sums.reader import load
from evaluation import linked
from evaluation.long_context import digest
from revision_intervention import __main__ as parent

from . import panel

PROMPTS = ("intact", "moved")


def inputs(root, pilot, arm, expected):
    binding, roster, _, path = parent.prepare(root, pilot, arm, expected)
    check(
        arm in ("H1", "F2") and binding["identity"]["arm"] == arm, "unregistered reader"
    )
    complete = list(linked.documents(pilot, 0, 1))
    check(
        linked._commitment([m for m, _, _ in complete]) == linked.BINDINGS,
        "wrong linked inventory",
    )
    check(
        [m for m, _, _ in roster]
        == [m for m, _, _ in complete if m["task"] == "update"]
        and [(m["domain"], m["id"]) for m, _, _ in roster]
        == [(lang, doc) for lang in panel.LANGUAGES for doc in panel.DOCS],
        "wrong roster",
    )
    worlds = [
        (m, (panel.original(m, x, a), *panel.build(m, x, a))) for m, x, a in roster
    ]
    tags = [w.fingerprint for _, sets in worlds for w in sets]
    check(len(set(tags)) == 24, "duplicated layout")
    here = Path(__file__).parent
    return (
        dict(
            version=panel.VERSION,
            parent=binding,
            inventory=linked.BINDINGS,
            worlds=digest(tags),
            tokenizer=linked.TOKENIZER,
            prompts=list(PROMPTS),
            layouts=[-1, 0, 1],
            protocol=digest(
                [
                    sha(p)
                    for p in (
                        __file__,
                        panel.__file__,
                        control.__file__,
                        index.__file__,
                        parent.__file__,
                        here / "DESIGN.md",
                        here / "PROTOCOL.md",
                    )
                ]
            ),
            torch=str(torch.__version__),
        ),
        worlds,
        path,
    )


def select(x):
    live = control.lexical(x)
    canonical = panel.canonical(x, live)
    return list(live), list(canonical)


@torch.inference_mode()
def predict(m, past, x, seed):
    """Only the visible prefix and deterministic seed are available here."""
    original, ordered = select(x)
    bundle, actual = linked._read(m, past, seed, "learned")
    check(actual["pages"] == original, "neural route differs from reference")
    if ordered != original:
        bundle, details = linked._read(m, past, seed, "forced", ordered)
        check(details["pages"] == ordered, "wrong canonical ordering")
    output, first, _ = linked._predict(m, bundle, seed)
    return dict(pages=ordered, prediction=output.tolist()), first.float().softmax(-1)


def _spot(i, w, j):
    return (i == 0 and w.index == -1 and j == 0) or (
        i == 7 and w.index in (0, 1) and j == 15
    )


def score_world(m, i, world, seed):
    state = None
    cursor = 0
    answers = []
    parity = []
    for j in range(16):
        clean = panel.prefix(world, j)
        start = len(clean) - 32
        fork = m.commit(linked._tensor(m, clean[None, cursor:start]), state)
        out = {}
        for name in PROMPTS:
            x = clean if name == "intact" else panel.prefix(world, j, True)
            branch = m.commit(linked._tensor(m, x[None, start:]), fork)
            if name == "intact":
                state = branch
            response, probs = predict(m, branch, x, seed + j)
            if _spot(i, world, j):
                full = m.commit(linked._tensor(m, x[None, :]))
                independent, p = predict(m, full, x, seed + j)
                tv = float(0.5 * (p - probs).abs().sum())
                check(response == independent and tv < 0.01, "streaming parity failed")
                parity.append(tv)
                del full
            out[name] = response
        answers.append(out)
        cursor = len(clean)
    check(cursor == 16352, "wrong stream length")
    return answers, parity


def validate(doc, i, meta, worlds):
    check(
        set(doc) == {"meta", "replies", "tv"}
        and doc["meta"] == meta
        and len(doc["replies"]) == 3,
        "incomplete layouts",
    )
    check(
        len(doc["tv"]) == (2 if i == 0 else 4 if i == 7 else 0)
        and all(type(n) is float and 0 <= n < 0.01 for n in doc["tv"]),
        "bad parity",
    )
    rows = []
    reordered = checks = 0
    for j, label in enumerate(worlds[1].labels):
        row = dict(
            band=label.band,
            pivot_original_latest=label.pivot_original_latest,
            first=label.first,
            pivot_newer_world=int(label.pivot != label.later),
        )
        for name in PROMPTS:
            observations = []
            contents = []
            for w, replies in zip(worlds, doc["replies"], strict=True):
                check(
                    len(replies) == 16 and set(replies[j]) == set(PROMPTS),
                    "wrong prompts",
                )
                values = replies[j][name]
                label_w = w.labels[j]
                x = panel.prefix(w, j, name == "moved")
                native, pages = select(x)
                ids = values["prediction"]
                check(
                    set(values) == {"pages", "prediction"}
                    and values["pages"] == pages
                    and all(type(t) is int for t in values["pages"])
                    and type(ids) is list
                    and len(ids) == 4
                    and all(type(t) is int and 0 <= t < panel.VOCAB for t in ids),
                    "bad response",
                )
                reordered += int(native != pages)
                checks += 1
                known = set(pages) == {label_w.earlier, label_w.later}
                contents.append(x.reshape(-1, 16)[pages].tobytes() if known else None)
                observations.append(
                    dict(
                        **values,
                        complete=int(known),
                        earlier=int(tuple(ids) == label_w.old),
                        later=int(tuple(ids) == label_w.answer),
                    )
                )
            if contents[1] is not None and contents[2] is not None:
                check(contents[1] == contents[2], "canonical support differs")
            row[name] = observations
        rows.append(row)
    check(checks == 96, "incomplete document")
    return dict(meta=meta, rows=rows), reordered


@torch.inference_mode()
def run(root, pilot, arm, expected, private, receipt=None, replay=False):
    registration, worlds, path = inputs(root, pilot, arm, expected)
    if not replay:
        private.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not (private / "bind.json").exists():
            check(
                not private.is_symlink()
                and not any(private.iterdir())
                and receipt is None,
                "unexpected previous result",
            )
            custody.emit(private / "bind.json", registration)
    cache, chain = parent.snapshot(private, receipt, not replay)
    check(cache[0] == registration, "incompatible execution")
    if not replay:
        m, identity = load(path, expected, 16384)
        check(identity == registration["parent"]["identity"], "wrong checkpoint")
    docs = []
    reordered = 0
    tv = []
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for i, (meta, sets) in enumerate(worlds):
            saved = i + 1 < len(cache)
            if saved:
                doc = cache[i + 1]
            else:
                check(not replay, "incomplete cache")
                seed = (
                    210000
                    + linked.LANGUAGES.index(meta["domain"]) * 10000
                    + meta["id"] * 100
                )
                pieces = [score_world(m, i, w, seed) for w in sets]
                doc = dict(
                    meta=meta,
                    replies=[r for r, _ in pieces],
                    tv=[v for _, t in pieces for v in t],
                )
            result, changes = validate(doc, i, meta, sets)
            if not saved:
                dest = private / parent.FILES[i + 1]
                custody.emit(dest, doc)
                check(custody.consume(chain, dest) == doc, "corrupted response")
                print(
                    i + 1,
                    "documents complete receipt=" + chain.hexdigest(),
                    file=sys.stderr,
                    flush=True,
                )
            tv.extend(doc["tv"])
            reordered += changes
            docs.append(result)
    check(len(tv) == 6, "missing validation")
    return (
        dict(
            registration=registration,
            split="development",
            receipt=chain.hexdigest(),
            prompts=768,
            writer=404736,
            generated=3072,
            reordered=reordered,
            parity=dict(
                prefills=len(tv),
                writer=2 * 14432 + 4 * 16352,
                generated=24,
                maximum_tv=max(tv),
            ),
        ),
        docs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "pilot", "private"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--arm", choices=("H1", "F2"), required=True)
    parser.add_argument("--expected", required=True)
    parser.add_argument("--receipt")
    parser.add_argument("--replay", action="store_true")
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(**vars(parser.parse_args()))[0],
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
