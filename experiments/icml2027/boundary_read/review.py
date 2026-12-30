"""Replay all legal addresses, independent paired intervals and aggregate-only comparisons."""

from argparse import ArgumentParser
from collections import Counter
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from architecture import archive
from data import sha
from evaluate import panel
from ops.controller import save
from query_coverage.search import search
from query_replay import binding
from query_replay.binding import LANGUAGES, require

from . import measure, routes, summary, worker


def paired_check(rows, stats):
    """Replay the two primary endpoints via independent prompt multiplicities and sorted order."""
    rng = np.random.Generator(np.random.PCG64(20261230))
    counts = np.zeros((10000, 40), dtype=np.int16)
    for i, draw in enumerate(rng.integers(0, 20, (10000, 40))):
        counts[i, :20] = np.bincount(draw[:20], minlength=20)
        counts[i, 20:] = np.bincount(draw[20:], minlength=20)
    for a, b in (("full", "native"), ("evidence", "wrong")):
        values = [r["intact"][a]["nll"] - r["intact"][b]["nll"] for r in rows]
        samples = np.sort(counts @ np.asarray(values, dtype=np.float64) / 40)
        rec = stats["primary"][a + "_minus_" + b]
        require(
            math.isclose(math.fsum(values) / 40, rec["estimate"], rel_tol=0, abs_tol=2e-12),
            "Primary contrast disagreement",
        )
        for q, observed in zip((0.025, 0.975), rec["ci95"], strict=True):
            p = q * 9999
            low = math.floor(p)
            value = samples[low] + (p - low) * (samples[low + 1] - samples[low])
            require(
                math.isclose(value, observed, rel_tol=0, abs_tol=2e-12),
                "Primary interval disagreement",
            )
    return True


def independent_routes(table, planes, prompt):
    """Rebuild posting membership by comparing sign disagreements for every page."""
    early = search(table, planes, prompt[:-32], first=True)
    keys = F.normalize(
        table.index_select(0, prompt).view(-1, 16, table.size(1)).mean(1), dim=-1, eps=1e-6
    )
    bank = keys[:-3]
    require(len(bank) == routes.POOL, "Invalid reference pool")
    codes = []
    for chunk in keys.split(256):
        codes.extend(archive.hashes(chunk[None], planes)[0].T.tolist())
    codes = codes[: routes.POOL]
    q = keys[-1]
    scores = (q * bank).sum(-1).tolist()
    full = sorted(range(len(bank)), key=lambda i: (-scores[i], i))
    margins = (q.reshape(1, -1) @ planes).reshape(4, 12).tolist()
    result = dict(native=early.ranked[:2], full=tuple(full[:2]))
    for name, depth, flips in (("exact", 16, 0), ("singles", 4, 1), ("cube", 2, 3)):
        posted = set()
        for col, vector in enumerate(margins):
            base = sum(1 << j for j, x in enumerate(vector) if x >= 0)
            weak = sum(1 << j for j in sorted(range(12), key=lambda j: abs(vector[j]))[:3])
            used = Counter()
            for i in reversed(range(len(codes))):
                code = codes[i][col]
                diff = base ^ code
                if not (diff & ~weak) and diff.bit_count() <= flips and used[code] < depth:
                    posted.add(i)
                    used[code] += 1
        for i in reversed(range(len(codes))):
            if len(posted) >= 2:
                break
            posted.add(i)
        result[name] = tuple(i for i in full if i in posted)[:2]
    return result


def compare(stats, original, multiprobe):
    """Compare domain counts on intact prompts and GPU versus CPU split-prefill outcomes."""
    comparison = {}
    for language in LANGUAGES:
        prior = multiprobe["domains"][language]
        gpu = original["intervals"][-1]["development"]["domains"][language]
        group = stats["languages"][language]["arms"]
        for name in routes.LIVE:
            first = name == "native"
            policy = "exact" if first else name
            hits = prior["reads"]["first" if first else "common"][policy]["hits"]["selected"]
            require(group[name]["intact"]["hit"] == hits, "Independent index hit count mismatch")
        native = group["native"]
        cpu = {**native["intact"], "removed": native["removed"]["exact"]}
        reported = {k: gpu[k] for k in ("hit", "first", "exact", "removed")}
        comparison[language] = dict(
            cpu=cpu,
            gpu=dict(**reported, nll=gpu["mean_nll"]),
            count_changes={k: cpu[k] - v for k, v in reported.items()},
            nll_change=cpu["nll"] - gpu["mean_nll"],
        )
    return comparison


def changes(rows):
    """Changes to the generated strings, including switches between two incorrect predictions."""
    out = {}
    for a, b in summary.PAIRS:
        by_history = out[a + "_minus_" + b] = {}
        for h in measure.HISTORIES:
            pairs = [(r[h][a], r[h][b]) for r in rows]
            by_history[h] = dict(
                pair=sum(left["pair"] != right["pair"] for left, right in pairs),
                first_id=sum(left["ids"][0] != right["ids"][0] for left, right in pairs),
                string=sum(left["ids"] != right["ids"] for left, right in pairs),
            )
    return out


def aggregate(a):
    source = worker.identity(a.slot)
    require(worker.digest(source) == a.expected and routes.ARMS == summary.ARMS, "Wrong source")
    before = worker.terminal(a.out, source, a.complete)
    table, cfg, _, checksum = binding.load(a.slot, source["report"], a.checkpoint)
    planes = archive.projections(cfg.embed_width, cfg.index_seed, "cpu")
    rows = []
    for row, (key, prompts, target) in zip(
        before["rows"], measure.inputs(panel(a.data)), strict=True
    ):
        rows.append(measure.unpack(row, key, target, cfg.text_vocab))
        for name, prompt in zip(measure.HISTORIES, prompts, strict=True):
            ref = independent_routes(table, planes, prompt)
            require(
                set(ref) == set(routes.LIVE)
                and all(tuple(row[name][arm]["pair"]) == v for arm, v in ref.items()),
                "Different ordered legal pair",
            )
    stats = summary.summarize(rows)
    require(
        stats["draws"] == source["draws"]
        and stats["seed"] == source["seed"]
        and paired_check(rows, stats),
        "Inconsistent primary endpoints",
    )
    original, reference = worker.references(a.slot)
    comparisons = compare(stats, original, reference)
    require(
        checksum == source["checkpoint"] == sha(a.checkpoint)
        and worker.identity(a.slot) == source
        and before == worker.terminal(a.out, source, a.complete),
        "Input drift during replay",
    )
    return dict(
        source=source,
        receipt=a.complete,
        analysis=worker.digest(
            {name: sha(worker.HERE / name) for name in ("review.py", "summary.py")}
        ),
        analysis_checks=dict(replayed_pairs=40 * 2 * 5, primary_intervals=2, matched_hits=True),
        native_comparison=comparisons,
        changes=changes(before["rows"]),
        results=stats,
    )


def main():
    os.umask(0o077)
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--slot", type=int, choices=(37, 38), required=True)
    for k in ("data", "out", "checkpoint", "aggregate"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--complete", required=True)
    p.add_argument("--expected", required=True)
    a = p.parse_args()
    worker.configure()
    worker.private(a.aggregate.parent)
    require(
        a.aggregate.resolve() == a.aggregate
        and not a.aggregate.exists()
        and not any(a.aggregate.is_relative_to(q) for q in (a.data, a.out, a.checkpoint.parent)),
        "Fresh private aggregate required",
    )
    with torch.inference_mode(), torch.autocast("cpu", enabled=False):
        report = aggregate(a)
    save(a.aggregate, report, exclusive=True)
    print("aggregate", sha(a.aggregate))


if __name__ == "__main__":
    main()
