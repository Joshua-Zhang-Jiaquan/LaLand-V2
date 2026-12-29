"""Prefix-only development coverage, with a per-question check against the original H100 run."""

import argparse
from collections import Counter
from pathlib import Path
import numpy as np

from bridge_probe.conditional import ConditionalIndex
from data import check, read, sha, save
from evaluate import panel, probe
from evaluation import linked
from ops.report import causal_development

S17 = "769601fffb49208a3fa4a42daceaa5499c9aa0ab5702a7f804d745e5827f8572"


def decision(choice, cut, required, stale=None):
    direct = choice.lexical
    alt = choice.protected
    check(
        choice.posting_slots <= 124 and choice.count_reads <= 30 and choice.staged_pages <= 128,
        "unbounded proposals",
    )
    check(direct[0] == alt[0], "changed first page")

    def valid(ids):
        return len(set(ids)) == len(ids) and min(ids) >= 0 and max(ids) < cut // 16 - 1

    check(
        valid(required) and all(len(pair) == 2 and valid(pair) for pair in (direct, alt)),
        "invalid prefix pages",
    )
    hit, replace = [int(set(required) <= set(pair)) for pair in (direct, alt)]
    return Counter(
        queries=1,
        required=len(required),
        lexical=hit,
        protected=replace,
        gains=(1 - hit) * replace,
        losses=hit * (1 - replace),
        new_pair=int(alt != direct),
        first=int(direct[0] in required),
        lexical_selected=sum(int(i in direct) for i in required),
        protected_selected=sum(int(i in alt) for i in required),
        lexical_stale=int(stale in direct),
        protected_stale=int(stale in alt),
        stale_first=int(stale == direct[0]),
        postings=choice.posting_slots,
        frequency_reads=choice.count_reads,
        staged_pages=choice.staged_pages,
    )


def summarize(docs):
    keys = sorted(docs)
    check(len(keys) == 8 and all(len(docs[k]) == 4 for k in keys), "unexpected development strata")
    sums = Counter()
    tasks = {a: Counter() for a in linked.TASKS}
    for k in keys:
        for d in docs[k]:
            tasks[k[1]].update(d)
            sums.update(d)
    check(
        sums["queries"] == 512
        and sums["required"] == 768
        and all(c["queries"] == 128 for c in tasks.values()),
        "incomplete linked panel",
    )
    x = np.array([[(v["gains"] - v["losses"]) / 16 for v in docs[k]] for k in keys])
    ix = np.random.default_rng(42).integers(4, size=(8, 10000, 4))
    delta = x[np.arange(8)[:, None, None], ix].mean((0, 2))
    return dict(
        overall=sums,
        tasks=tasks,
        change=dict(
            estimate=float(x.mean()),
            ci95=np.quantile(delta, [0.025, 0.975]).tolist(),
            seed=42,
            draws=10000,
            unit="document",
            strata="language and task",
        ),
    )


def replay(private, pilot, reports):
    report_path = reports / "s17-lexical-s42.json"
    report = read(report_path)
    raw = read(private / "results/s17-lexical-s42/dev-512.json")
    check(
        report["checkpoint"] == S17
        and report["step"] == 512
        and report["split"] == "development"
        and causal_development(raw, "research") == report["intervals"][-1]["development"],
        "unmatched development",
    )
    ref = raw["linked"]["records"]
    check(len(ref) == 32 and linked._commitment(ref) == linked.BINDINGS, "wrong linked commitment")
    docs = {}
    for (meta, tokens, annotations), old in zip(linked.documents(pilot, 0, 1), ref, strict=True):
        check(all(old[k] == v for k, v in meta.items()), "unmatched question origin")
        task = meta["task"]
        idx = ConditionalIndex()
        prev = 0
        doc = Counter()
        for i, (ann, prior) in enumerate(zip(annotations, old["answers"], strict=True)):
            cut = ann["answer"][0]
            choice = idx.extend(tokens[prev:cut]).compare_routes()
            prev = cut
            need = linked.required_pages(task, ann["evidence"])
            stale = ann["evidence"][0] // 16 if task == "update" else None
            x = decision(choice, cut, need, stale)
            check(
                i == prior["query"]
                and prior["pages"] == x["required"]
                and prior["selected"] == x["lexical_selected"]
                and prior["stale_page"] == x["lexical_stale"],
                "native lexical mismatch",
            )
            doc.update(x)
        check(doc["queries"] == 16, "wrong document size")
        docs.setdefault((meta["domain"], task), []).append(doc)
    result = summarize(docs)
    check(
        result["overall"]["lexical"] == raw["linked"]["overall"]["complete_hits"],
        "unmatched aggregate",
    )
    baseline = {(r["domain"], r["id"]): r for r in raw["trials"]}
    dev = panel(pilot)
    singles = {}
    for d, name in enumerate(linked.LANGUAGES):
        c = Counter()
        for j in range(20):
            trials, _, pos = probe(dev[d, j], 16384, j, 4200 + d * 100 + j)
            x = decision(
                ConditionalIndex().extend(trials[0]).compare_routes(), len(trials[0]), [pos // 16]
            )
            check(x["lexical"] == baseline.pop((name, j))["hit"], "different single-key panel")
            c.update(x)
        singles[name] = c
    check(not baseline, "unexpected single-key records")
    return dict(
        split="development",
        exploratory=True,
        generation=False,
        report=sha(report_path),
        checkpoint=S17,
        panel=linked.PANEL,
        bindings=linked.BINDINGS,
        linked=result,
        single_key=singles,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("private", "pilot", "reports", "out"):
        cli.add_argument("--" + k, type=Path, required=True)
    args = cli.parse_args()
    check(not args.out.exists(), "use a new path")
    save(args.out, replay(args.private, args.pilot, args.reports))
