"""CPU-only binding measurements with a native replay and two independent estimators."""

from argparse import ArgumentParser
import os
from pathlib import Path
import sys
from time import monotonic

import torch

from analysis_dev.conditional_cpu import load_cpu
from content_reader import panel
from data import check, read, sha
from ops.controller import save
from read_horizon import worker as earlier
from shared_dev import protocol as p

from . import analysis, independent, scoring

HERE = Path(__file__).resolve().parent
FILES = {"__init__.py", "analysis.py", "independent.py", "reads.py", "scoring.py", "worker.py"}
DESIGN = "72abbf4ef1f476fe164a550efc552031e67df6be7d13f31b50dd11d40d5f6151"
REFERENCE = "c0b200d264ef302eb4fe0ecbd498e6c467655c418eb33d6d13123449dfc1d30c"
HORIZON = "1b87af6de0804e7d14c884fb6037464f584dfe57722362ea01441e9cd2c20165"
STAT = earlier.STAT.with_name("shared-generation.json")
TEXT = STAT.with_name("read-horizon.json")


def identity():
    check(
        sha(STAT) == REFERENCE and sha(TEXT) == HORIZON and sha(HERE / "DESIGN.md") == DESIGN,
        "wrong design or references",
    )
    base = earlier.identity()
    parent = p.identity("generation", "native")
    public = read(STAT)
    nat = public["runs"]["native"]
    check(
        base == read(TEXT)["source"]
        and parent["software"] == public["source"]
        and nat["source_sha256"] == p.digest(parent)
        and public["split"] == "development"
        and public["family"] == "generation"
        and public["scheduled_training"] is False
        and public["exploratory"] is True
        and p.COUNTS["generation"] == 72
        and scoring.ARMS == earlier.ARMS
        and scoring.VISIBLE == 4064
        and scoring.TOL == 1e-7,
        "mismatched panel, scoring rule or native code",
    )
    check(set(x.name for x in HERE.glob("*.py")) == FILES, "unexpected implementation")
    for name, m in tuple(sys.modules.items()):
        if name.split(".")[0] == HERE.name and "tests" not in name.split(".") and m is not None:
            path = Path(m.__file__).resolve()
            check(path.parent == HERE and path.name in FILES, "mixed code roots")
    return dict(
        protocol="s17-binding-horizon-development-v1",
        kind="generation",
        split="development",
        exploratory=True,
        scheduled_training=False,
        eligible_for_nomination=False,
        device="cpu",
        precision="bf16",
        numpy=base["numpy"],
        torch=base["torch"],
        checkpoint=base["checkpoint"],
        sidecar=base["sidecar"],
        data=base["data"],
        source=p.digest({k: sha(HERE / k) for k in FILES}),
        spec=DESIGN,
        parent=REFERENCE,
        parent_source=p.digest(parent),
        parent_receipt=nat["receipt"],
        text=HORIZON,
        ordered_arms=list(scoring.ARMS),
        visible=scoring.VISIBLE,
        tolerance=scoring.TOL,
        seed=20261230,
        draws=10000,
        documents=72,
        primary="RF_minus_FF_linked_exact",
    )


def parents(path, source):
    earlier.private(path)
    src = p.identity("generation", "native")
    check(p.digest(src) == source["parent_source"], "changed reference code")
    rows, seconds = p.open_packet(path, src, source["parent_receipt"])
    check(
        len(rows) == 72 and seconds == read(STAT)["runs"]["native"]["wall_seconds"],
        "changed reference receipt",
    )
    return rows


def batches(root, refs):
    for i, ((kind, inputs), ref) in enumerate(zip(p.inputs(root, "generation"), refs, strict=True)):
        key = p.key(kind, inputs)
        check(
            kind == ("linked" if i < 32 else "single")
            and ref["key"] == key
            and ref["label"] == kind,
            "wrong document or order",
        )
        if kind == "single":
            check(
                ref["result"]["identity"] == key
                and set(ref["result"]["scores"]) == set(panel.CONDITIONS),
                "changed binding conditions",
            )
        else:
            check(len(ref["result"]) == key["answers"] == 16, "wrong question count")
        yield i, kind, inputs, key, ref["result"]


def geometry(kind, inputs, key, ref):
    if kind == "linked":
        task = key["document"]["task"]
        for ann, v in zip(inputs[2], ref, strict=True):
            cut, end = map(int, ann["answer"])
            yield cut, end - cut, scoring.required(task, ann), task, v
    else:
        check(kind == "single", "unknown document group")
        for name in panel.CONDITIONS:
            yield 16352, 4, scoring.locations(name, key, 16352), name, ref["scores"][name]


def checked(sample, cut, tokens, starts, name, ref):
    check(set(sample) == {"native", "pair", "recent", "item"}, "unexpected measurement fields")
    item = sample["item"]
    analysis._answer(item, name)
    check(
        item["distances"] == [cut - x for x in starts] and item["tokens"] == tokens,
        "different labels or boundary",
    )
    full, short = sample["pair"], sample["recent"]
    err = scoring.check_native(sample["native"], full, tokens, ref)
    n = item["arms"]["FF"]
    check(
        all(
            n[x] == sample["native"][x] for x in ("first", "exact", "causal_nll", "stale") if x in n
        ),
        "reported reference differs",
    )
    for arm, v in item["arms"].items():
        pair = full if arm[1] == "F" else short
        check(
            type(pair) is list
            and len(pair) == len(set(pair)) == 2
            and all(type(k) is int and 0 <= k < cut // 16 - 1 for k in pair),
            "invalid selected pair",
        )
        check(
            v["selected"] == sum(x // 16 in pair for x in starts)
            and v["far_slots"] == sum(x * 16 < cut - 4064 for x in pair),
            "incorrect coverage",
        )
        if full == short:
            check(v == item["arms"][arm[0] + "F"], "same search produced different predictions")
    check((short != full) == (n["far_slots"] > 0), "changed search without truncation")
    return err


def unpack(row, kind, inputs, key, ref):
    check(set(row) == {"key", "answers"} and row["key"] == key, "changed input identity")
    errors = [
        checked(v, *g)
        for v, g in zip(row["answers"], geometry(kind, inputs, key, ref), strict=True)
    ]
    doc = key["document"] if kind == "linked" else key
    return (
        dict(
            kind=kind,
            language=doc["domain"],
            task=doc.get("task", "single"),
            id=doc["id"],
            answers=[v["item"] for v in row["answers"]],
        ),
        errors,
    )


def run(a, source, refs):
    earlier.checkpoint(a.checkpoint)
    rows = p.payload(a.out, source, resume=a.resume)
    sec = read(a.out / "progress.json")["seconds"] if a.resume else 0.0
    model = load_cpu(a.checkpoint, a.data)
    start = monotonic()
    pin = a.resume
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for i, kind, inputs, key, ref in batches(a.data, refs):
            if i < len(rows):
                unpack(rows[i], kind, inputs, key, ref)
                continue
            check(i == len(rows), "skipped input")
            scorer = scoring.document if kind == "linked" else scoring.single
            row = dict(key=key, answers=scorer(model, *inputs, ref))
            unpack(row, kind, inputs, key, ref)
            rows.append(row)
            pin = p.persist(a.out, source, rows, sec + monotonic() - start)
            print("sealed unit", len(rows), 72, pin, flush=True)
    del model
    earlier.checkpoint(a.checkpoint)
    check(
        sha(a.checkpoint) == source["checkpoint"]
        and source == identity()
        and parents(a.parent, source) == refs,
        "changed input",
    )
    end = p.finish(a.out, source, pin)
    p.open_packet(a.out, source, end)
    print("complete", end, flush=True)


def review(a, source, refs):
    earlier.private(a.out)
    check(
        earlier.canonical(a.aggregate)
        and not a.aggregate.exists()
        and not any(a.aggregate.is_relative_to(x) for x in (a.data, earlier.ROOT, a.parent, a.out)),
        "new private aggregate required",
    )
    earlier.private(a.aggregate.parent)
    rows, seconds = p.open_packet(a.out, source, a.complete)
    records, errors = [], []
    for i, kind, inputs, key, ref in batches(a.data, refs):
        record, err = unpack(rows[i], kind, inputs, key, ref)
        records.append(record)
        errors.extend(err)
    stats = analysis.summarize(records)
    check(
        seconds > 0
        and len(errors) == 752
        and max(errors) <= scoring.TOL
        and stats["bootstrap_seed"] == source["seed"]
        and stats["draws"] == source["draws"]
        and independent.verify(records, stats["primary"]) is True,
        "failed primary replay",
    )
    census = independent.census(records)
    check(
        source == identity()
        and parents(a.parent, source) == refs
        and rows == p.open_packet(a.out, source, a.complete)[0],
        "changed packet",
    )
    result = dict(
        source=source,
        receipt=a.complete,
        results=stats,
        census=census,
        checks=dict(
            native_queries=len(errors), max_native_error=max(errors), independent_primary=True
        ),
    )
    save(a.aggregate, result, exclusive=True)
    print("aggregate", sha(a.aggregate), flush=True)


def main():
    os.umask(0o077)
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("mode", choices=("identity", "preflight", "run", "review"))
    for k in ("data", "parent", "out", "checkpoint", "aggregate"):
        parser.add_argument("--" + k, type=Path)
    for k in ("expected", "resume", "complete"):
        parser.add_argument("--" + k)
    a = parser.parse_args()
    source = identity()
    if a.mode == "identity":
        print(p.digest(source), flush=True)
        return
    check(
        a.expected == p.digest(source)
        and (a.mode == "run" or a.resume is None)
        and ((a.mode == "review") == bool(a.complete) == bool(a.aggregate))
        and ((a.mode == "review") == (a.checkpoint is None)),
        "wrong mode or source",
    )
    check(
        earlier.canonical(a.data)
        and a.data.is_dir()
        and earlier.canonical(a.parent)
        and earlier.canonical(a.out)
        and not a.out.is_relative_to(a.data)
        and not a.out.is_relative_to(a.parent)
        and not a.out.is_relative_to(earlier.ROOT)
        and not a.parent.is_relative_to(a.out),
        "invalid paths",
    )
    earlier.private(a.out.parent)
    refs = parents(a.parent, source)
    if a.mode == "preflight":
        earlier.checkpoint(a.checkpoint)
        check(sha(a.checkpoint) == source["checkpoint"], "checkpoint changed")
        total = sum(
            1 for _, k, x, key, ref in batches(a.data, refs) for _ in geometry(k, x, key, ref)
        )
        check(total == 752, "input mismatch")
        print("verified", len(refs), "documents", total, "queries", flush=True)
    elif a.mode == "run":
        run(a, source, refs)
    else:
        review(a, source, refs)


if __name__ == "__main__":
    main()
