"""Measure only the two registered, already-scored panels. No fitting or GPU use."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import torch

from confirmation_training.binding import bind
from dual_history import crop, run as historical
from restart_audit import check, digest, file_hash, read
from short_reader_262 import __main__ as development
from suffix_cache.index import Index
from . import scoring, stats

HERE = Path(__file__).resolve().parent
DESIGN = "450a3852ac99b699edb8f1236c3ba3441f1dceafe7121c4b7b23ce9ac5c4e9a2"
PARENT = "a661a7686681ce992db0d502e693c49cfe7f8b9154d283ac157bf9d1924cd8bd"
CACHE = "597a6fc5503291b1e40caaa3a844d3c807acc2310d7b34901a598c36c21e3429"
OLD = (
    (
        "b7fe18366a7e27810f0d31ddc5c42b0f506c5ab33d36c6f89995ab9f74c1b00a",
        "0371f1946512d41394ba48475203fd545d536b980057a6064d5bfbe7231e1cff",
    ),
    (
        "e02808388ad10ffefa55dea53fc04261da29bbae8613a9a4220a1dae6abcbd8b",
        "b1480525a37c9e003c3aea4c8371187cfbc3407e2ce59aea9253a256a9c48d88",
    ),
)
SOURCES = (
    "mass_floor/reader.py",
    "mass_floor/scoring.py",
    "mass_floor/stats.py",
    "mass_floor/run.py",
    "mass_reference/__init__.py",
    "interval_copy/__init__.py",
    "dual_history/__init__.py",
    "dual_history/run.py",
    "suffix_cache/engine.py",
    "suffix_cache/index.py",
    "history_guard/__init__.py",
    "reader_transfer_131/effects.py",
    "short_reader_262/__main__.py",
    "short_reader_262/index.py",
    "short_reader_262/__init__.py",
    "cache_131/engine.py",
    "confirmation_training/binding.py",
)


def sources():
    check(file_hash(HERE / "DESIGN.md") == DESIGN, "changed treatment")
    return {k: file_hash(HERE.parent / k) for k in SOURCES}


def run_metadata():
    check(
        torch.get_num_threads() == 1 and torch.get_default_device().type == "cpu",
        "historical CPU process only",
    )
    return dict(
        version="mass-floor-v1",
        cycle=4,
        arm="F2",
        seed=42,
        design=DESIGN,
        eligible_for_selection=False,
        draws=10000,
        numpy=str(np.__version__),
        torch=str(torch.__version__),
        code=sources(),
    )


def postings(seq):
    table = Index(len(seq))
    for token in seq[:-256].tolist():
        table.append(token)
    rows = []
    for t in range(len(seq) - 256, len(seq)):
        check(table.position == t, "wrong posting cursor")
        rows.append(table.lookup())
        table.append(int(seq[t]))
    return rows


def historical_panel(seq, partner):
    _, _, _, swap = historical.c.histories(seq, partner)
    cut = historical.c.EXCHANGE
    check(cut == 65280 and len(seq) == 131072, "changed history width")
    a, b = postings(seq), postings(swap)
    short = [crop(row, 65536) for row in a]
    near = [crop(row, cut) for row in a]
    check(near == [crop(row, cut) for row in b], "changed local postings")
    fingerprint = sha256(
        json.dumps([short, near, a, b], separators=(",", ":")).encode()
    ).digest()
    return ((seq, cut, a), (swap, cut, b)), fingerprint


def match(x, y):
    for key in ("mean", "ci95"):
        check(
            np.allclose(x[key], y[key], atol=1e-11, rtol=0),
            "earlier measurement not reproduced",
        )


def old_checks(summary, old, level):
    for key, prior in (
        ("buffer", "buffer"),
        ("uncapped", "full_budget"),
        ("filtered", "capped"),
    ):
        match(summary["levels"][key]["intact"], old[prior + ".loss"])
        match(summary["risk"][key]["intact"]["worst"], old[prior + ".worst"])
        a = summary["risk"][key]["intact"]
        b = level[prior]
        check(
            a["intervals_above_cap"] == b["intervals_above_cap"]
            and abs(a["max_interval"] - b["max_interval"]) <= 1e-10,
            "old span evidence",
        )


def evaluate_training(root, pilot, archive):
    meta = run_metadata()
    record = read(HERE.parent / "interval_copy/comparison.json", PARENT)
    check(
        len(archive) == 2
        and record["seed"] == 42
        and record["arm"] == "F2"
        and not record["eligible_for_selection"],
        "wrong comparison",
    )
    pins, seals = map(tuple, zip(*OLD, strict=True))
    prior, (ids, bases, values) = historical.reproduce(
        root, pilot, archive, pins, seals, CACHE
    )
    check(
        ids.shape == (36, 2, 131072) and bases.shape == (2, 36, 2, 2, 256),
        "incomplete sources",
    )
    items = list(product(range(2), range(2)))
    scores = {i: [] for i in items}
    errors = {i: [] for i in items}
    order = sha256()
    for i, pair in enumerate(ids):
        for j, seq in enumerate(pair):
            views, witness = historical_panel(seq, pair[1 - j])
            order.update(witness)
            for key in items:
                t, w = key
                v = []
                for q, (s, c, rows) in enumerate(views):
                    val, error = scoring.episode(
                        rows, c, s, bases[t, i, j, w], filtered=True
                    )
                    for k, h in (("buffer", 1), ("full", 2 + q)):
                        check(
                            np.max(np.abs(val[k] - values[t, i, j, w, h, 2])) <= 2e-10,
                            "source probabilities",
                        )
                    v.append(val)
                    errors[key].append(error)
                # B and F coincide exactly when the outer index is cropped to B.
                truncated = {
                    name: v[0]["buffer"] for name in (*scoring.ALL, "filtered")
                }
                scores[key].append((v[0], truncated, v[1]))
        if (i + 1) % 6 == 0:
            print(i + 1, "training pairs", file=sys.stderr, flush=True)
    check(
        order.hexdigest() == prior["audit"]["order"] == record["ordered"],
        "changed candidate sequence",
    )
    groups = {}
    for key in items:
        t, w = key
        label = ("earlier", "primary")[t]
        width = ("neural65", "neural131")[w]
        result = stats.summarize(scoring.pack(scores[key], 36, True), primary=False)
        old_checks(
            result,
            record["results"][width][label],
            record["results"][width][label + "_counts"],
        )
        result["observed"] = scoring.summary(
            [a for a, _, _ in scores[key]], errors[key]
        )
        groups.setdefault(str((10882, 11394)[t]), {})[width] = result
    check(meta["code"] == sources(), "code drift")
    return dict(
        **meta,
        panel="scheduled_training",
        cache=CACHE,
        previous=PARENT,
        ordered=order.hexdigest(),
        results=groups,
    )


def evaluate_development(root, pilot, private, receipt, boundary, chain, archive, pin):
    meta = run_metadata()
    parent = read(archive, pin)
    storage = []

    def observe(panel, base):
        scores, counts = development.sparse(panel, base)
        storage.append((panel, scores))
        return scores, counts

    recovered = bind(development.run, sparse=observe)(
        root, pilot, boundary, chain, private, receipt=receipt, replay=True
    )
    check(
        digest(parent) == digest(recovered)
        and len(storage) == 1
        and parent["archive"] == receipt
        and parent["step"] == 11650
        and parent["select"] is False
        and parent["pairs"] == 20
        and parent["targets"] == 10240,
        "different development panel or prior result",
    )
    panel, native = storage[0]
    groups = [[], []]
    errs = [[], []]
    for i, seq in enumerate(panel):
        check(len(seq) == 262144, "unexpected length")
        swapped = np.concatenate((panel[i ^ 1][:130816], seq[130816:]))
        histories = (seq, seq[130816:], swapped)
        rows = [postings(s) for s in histories]
        near = [
            [crop(k, len(s) - 4096) for k in r]
            for s, r in zip(histories, rows, strict=True)
        ]
        check(
            near[0] == near[1] == near[2]
            and rows[1] == [crop(k, 130816) for k in rows[0]]
            and rows[1] == [crop(k, 130816) for k in rows[2]],
            "incorrect index intervention",
        )
        for j in range(2):
            views = []
            for h, (s, r) in enumerate(zip(histories, rows, strict=True)):
                val, error = scoring.episode(r, len(s) - 4096, s, native[i, j, 0])
                check(
                    np.max(np.abs(val["buffer"] - native[i, j, 1])) <= 2e-10
                    and np.max(np.abs(val["full"] - native[i, j, (3, 2, 4)[h]]))
                    <= 2e-10,
                    "changed short-reader probabilities",
                )
                views.append(val)
                errs[j].append(error)
            groups[j].append(views)
        if (i + 1) % 10 == 0:
            print((i + 1) // 2, "development pairs", file=sys.stderr, flush=True)
    output = {}
    for j, name in enumerate(("short", "long")):
        result = stats.summarize(scoring.pack(groups[j], 20, False), primary=(j == 0))
        result["observed"] = scoring.summary([a for a, _, _ in groups[j]], errs[j])
        old = parent["results"]["outcomes"]["all"]["paths"]
        match(result["levels"]["buffer"]["intact"], old[name + ".local"])
        for k, h in zip(stats.VIEWS, ("full", "buffer", "exchange"), strict=True):
            match(result["levels"]["full"][k], old[name + "." + h])
        output[name] = result
    check(meta["code"] == sources(), "code drift")
    return dict(
        **meta,
        panel="constructed_development",
        step=11650,
        previous=pin,
        reader=parent["reader"],
        boundary=boundary,
        chain=chain,
        ordered=parent["docs"],
        results=output,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = ArgumentParser(allow_abbrev=False)
    for arg in ("root", "pilot"):
        p.add_argument("--" + arg, type=Path, required=True)
    modes = p.add_subparsers(required=True)
    early = modes.add_parser("training", allow_abbrev=False)
    early.add_argument("--archive", nargs=2, type=Path, required=True)
    early.set_defaults(run=evaluate_training)
    late = modes.add_parser("development", allow_abbrev=False)
    for arg in ("private", "archive", "receipt", "boundary", "chain", "pin"):
        late.add_argument(
            "--" + arg,
            type=Path if arg in ("archive", "private") else str,
            required=True,
        )
    late.set_defaults(run=evaluate_development)
    args = vars(p.parse_args())
    print(
        json.dumps(args.pop("run")(**args), indent=2, sort_keys=True, allow_nan=False)
    )
