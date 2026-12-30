"""Verify the registered parent releases before selecting joint outcomes."""

from argparse import ArgumentParser
from pathlib import Path
import os
import sys
import time

import torch

from analysis_dev.conditional_cpu import load_cpu
from conditional_reader import receipts
from confirmation_training.binding import bind
from copy_calibration import fit, review
from data import check, read, sha
from shared_dev import protocol as p
from signature_dev import worker as earlier
from . import causal, generation, live, reconcile, text

HERE = Path(__file__).resolve().parent
FILES = {
    "__init__.py",
    "runtime.py",
    "generation.py",
    "text.py",
    "live.py",
    "causal.py",
    "worker.py",
    "reconcile.py",
}
ORDER = {
    "DESIGN.md": "545902b6d281dfe8b1141d97bf90783472464ac4ac4db1ca411432a2c024c82b",
    "EXECUTION.md": "04513c9713e9b01ee29c4ec93185ef9aeca63ebfd45d7aab01eaf3d0dbc7873b",
}
PAIR = {
    "generation": earlier.GENERATION,
    "text": "d9b07037862e7c6b33dcd5b1bb736e517ecfde2d0a2459623318645ad26cd8f0",
}
LOOKUP = {
    "generation": "411b199bd935257cc879839c435e3d2da9d7579a311f4ecc7c176b0e1aa060a5",
    "text": "63e1ea9dd9edd7d869d58c792439a2e400cbb1eea16cb98bb8381b55f4f66abe",
}


def identity(kind):
    check(
        kind in PAIR
        and __debug__
        and generation.CELLS == text.CELLS
        and text.DRAWS == 10000
        and text.SEED == 20261229
        and {q.name for q in HERE.glob("*.py")} == FILES
        and all(sha(HERE / k) == v for k, v in ORDER.items()),
        "different joint comparison",
    )
    for name, m in tuple(sys.modules.items()):
        if (
            name.split(".")[0] == "route_switch"
            and m is not None
            and "tests" not in name.split(".")
        ):
            q = Path(m.__file__).resolve()
            check(q.parent == HERE and q.name in FILES, "unexpected joint module")
    parent, paired, training = earlier.identity(kind, PAIR[kind])
    lookup = review.pinned(earlier.HERE / (kind + ".json"), LOOKUP[kind])
    check(parent == lookup["source"], "different lookup release")
    for route in p.ROUTES:
        original = p.identity(kind, route)
        check(
            p.digest(original) == paired["runs"][route]["source_sha256"],
            "original measurement changed",
        )
    source = dict(
        version="s17-joint-development-v1",
        kind=kind,
        split="development",
        exploratory=True,
        scheduled_training=False,
        eligible_for_nomination=False,
        device="cpu",
        precision="bf16",
        seed=text.SEED,
        draws=text.DRAWS,
        checkpoint=receipts.CHECKPOINT,
        design=ORDER,
        implementation=p.digest({k: sha(HERE / k) for k in FILES}),
        selector=parent["selector"],
        gate=parent["gate"],
        paired_sha256=PAIR[kind],
        lookup_sha256=LOOKUP[kind],
        previous=p.digest(parent),
    )
    return source, lookup, paired, training


def attach(unit, label, raw):
    """Restore only page identities from the same authenticated unit after score verification."""

    def item(measured, saved):
        check(
            "pair" not in measured
            and {k: v for k, v in measured.items() if k != "precision"}
            == {k: v for k, v in saved.items() if k not in ("pair", "work")},
            "different saved answer",
        )
        return dict(measured, pair=saved["pair"])

    if label == "linked":
        check(len(raw) == len(unit["answers"]) == 16, "linked alignment")
        return dict(unit, answers=[item(x, y) for x, y in zip(unit["answers"], raw, strict=True)])
    check(
        label == "single"
        and raw["identity"] == unit["identity"]
        and raw["scores"].keys() == unit["scores"].keys(),
        "single alignment",
    )
    return dict(unit, scores={k: item(x, raw["scores"][k]) for k, x in unit["scores"].items()})


def restore(panel, rows, kind):
    if kind == "text":
        result = {}
        for n in map(str, p.SIZES):
            visible = [doc for row in rows for doc in row["result"][n]]
            result[n] = []
            for summary, original in zip(panel[n], visible, strict=True):
                check(
                    summary == {k: v for k, v in original.items() if k not in ("pairs", "work")},
                    "different text observations",
                )
                result[n].append(dict(summary, pairs=original["pairs"]))
        return result
    check(kind == "generation" and len(rows) == 72, "wrong generation size")
    out = {"linked": [], "single": []}
    for i, entry in enumerate(rows):
        label = "linked" if i < 32 else "single"
        check(entry["label"] == label, "changed sequence")
        ref = panel[label][len(out[label])]
        out[label].append(attach(ref, label, entry["result"]))
    return out


def reproduce(args, root, lookup, paired, training):
    """Run the entire parent review and retain its verified in-memory decision inputs."""
    captured = []

    def remember(root, kind, paired, reader, observer, paths):
        panels = earlier.read_data(root, kind, paired, reader, observer, paths)
        captured.append((observer, panels))
        return panels

    result = bind(earlier.replay, read_data=remember)(
        args, root, lookup["source"], paired, training
    )
    check(
        len(captured) == 1 and p.digest(result) == p.digest(lookup["results"]),
        "different frozen decisions",
    )
    [(observer, (native, protected))] = captured

    def original(panel, route):
        packet, _ = p.open_packet(
            getattr(args, route), p.identity(args.kind, route), paired["runs"][route]["receipt"]
        )
        return restore(panel, packet, args.kind)

    return observer, original(native, "native"), original(protected, "protected")


def schedule(root, native, protected, flags):
    check(len(flags) == 752, "wrong generation inventory")
    j = 0
    for i, (label, args) in enumerate(p.inputs(root, "generation")):
        linked = i < 32
        count = 16 if linked else 6
        key = p.key(label, args)
        index = i if linked else i - 32
        check(label == ("linked" if linked else "single") and i < 72, "unexpected presentation")
        yield i, label, key, args, native[label][index], protected[label][index], flags[
            j : j + count
        ]
        j += count
    check(j == 752, "incomplete generation schedule")


def validate(record, i, label, key):
    check(
        set(record) == {"unit", "label", "key", "result"}
        and record["unit"] == i
        and record["label"] == label
        and record["key"] == key,
        "unpaired generation unit",
    )
    live.check_unit(label, record["result"])


def run(args, root, source, observer, native, protected):
    rows = p.payload(args.out, source, resume=args.resume)
    seconds = read(args.out / "progress.json")["seconds"] if args.resume else 0.0
    start = time.monotonic()
    m = load_cpu(args.checkpoint, root)
    pin = args.resume
    feed = schedule(root, native, protected, observer.generated())
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for i, label, key, unit, a, b, flags in feed:
            if i < len(rows):
                validate(rows[i], i, label, key)
                continue
            check(i == len(rows), "missing generation unit")
            outcome = live.run_unit(
                m, observer.reader, observer.model, observer.gate, label, unit, a, b, flags
            )
            item = dict(unit=i, label=label, key=key, result=outcome)
            validate(item, i, label, key)
            rows.append(item)
            pin = p.persist(args.out, source, rows, seconds + time.monotonic() - start)
            print("sealed unit", len(rows), 72, pin, flush=True)
    verify_end(args, source)
    final = p.finish(args.out, source, pin)
    p.open_packet(args.out, source, final)
    print("complete", final, flush=True)


def executed(args, root, source, observer, native, protected):
    rows, seconds = p.open_packet(args.out, source, args.complete)
    check(seconds > 0, "invalid execution time")
    by_panel = {"linked": [], "single": []}
    feed = schedule(root, native, protected, observer.generated())
    for (i, label, key, _, _, _, flags), row in zip(feed, rows, strict=True):
        validate(row, i, label, key)
        check(
            abs(row["result"]["accepted"] - sum(f.lookup for f in flags))
            <= row["result"]["decision_mismatches"],
            "unexplained acceptance count",
        )
        by_panel[label].append(row["result"])
    return live.summarize(by_panel["linked"], by_panel["single"])


def analyze(args, root, source, lookup, paired, observer, native, protected):
    if args.kind == "generation":
        result = generation.apply(native, protected, observer.generated())
        passed = reconcile.generation(result, paired["results"], lookup["results"])
        execution = (
            None
            if args.action == "analyze"
            else executed(args, root, source, observer, native, protected)
        )
    else:
        m = load_cpu(args.checkpoint, root)
        replay = causal.Replay(m, root, observer, native, protected)
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            result = text.apply(native, protected, observer.traces, replay)
        execution = replay.summary()
        passed = reconcile.text(result, paired["results"], lookup["results"])
    check(type(passed) is bool, "decision missing")
    return dict(
        source=source,
        receipt=args.complete,
        results=result,
        development_component_passed=passed,
        execution=execution,
    )


def owner(path):
    return (
        path.is_dir()
        and path == path.resolve()
        and path.stat().st_uid == os.geteuid()
        and not path.stat().st_mode & 0o077
    )


def preflight(args, source):
    run = args.action == "run"
    review_phase = args.action == "review"
    simulation = run or review_phase
    needs_model = run or args.kind == "text"
    check(
        (not simulation or args.kind == "generation")
        and (args.out is not None) == simulation
        and (args.checkpoint is not None) == needs_model
        and (args.aggregate is not None) == (not run)
        and (args.complete is not None) == review_phase
        and (args.resume is None or run)
        and args.expected == p.digest(source),
        "wrong command, digest or inputs",
    )
    paths = [args.native, args.protected, args.selector, args.gate_a, args.gate_b, args.data]
    if needs_model:
        paths.append(args.checkpoint)
    dest = args.out if run else args.aggregate
    if review_phase:
        paths.append(args.out)
    check(
        all(q and q.is_absolute() and q == q.resolve(strict=True) for q in paths)
        and dest.is_absolute()
        and dest == dest.resolve()
        and owner(dest.parent)
        and not any(dest.is_relative_to(q) for q in paths + [earlier.packets.ROOT])
        and not dest.is_symlink()
        and (args.resume is not None or not dest.exists())
        and args.native != args.protected
        and not args.gate_a.samefile(args.gate_b)
        and sha(args.selector) == source["selector"]
        and sha(args.gate_a) == sha(args.gate_b) == source["gate"]
        and (not needs_model or sha(args.checkpoint) == source["checkpoint"]),
        "private input or output mismatch",
    )
    return fit.source._root(args.data)


def verify_end(args, source):
    check(
        source == identity(args.kind)[0]
        and sha(args.selector) == source["selector"]
        and sha(args.gate_a) == sha(args.gate_b) == source["gate"]
        and (args.checkpoint is None or sha(args.checkpoint) == source["checkpoint"]),
        "inputs changed during comparison",
    )


def main():
    os.umask(0o077)
    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("action", choices=("identity", "analyze", "run", "review"))
    cli.add_argument("kind", choices=tuple(PAIR))
    for k in ("data", "gate-a", "gate-b", "selector", "checkpoint", "out", "aggregate", *p.ROUTES):
        cli.add_argument("--" + k, type=Path)
    for k in ("expected", "complete", "resume"):
        cli.add_argument("--" + k)
    args = cli.parse_args()
    source, lookup, paired, training = identity(args.kind)
    if args.action == "identity":
        print(args.kind, p.digest(source))
        return
    root = preflight(args, source)
    with torch.inference_mode():
        observer, a, b = reproduce(args, root, lookup, paired, training)
        print("matched lookup and both parent releases", flush=True)
        if args.action == "run":
            run(args, root, source, observer, a, b)
            return
        result = analyze(args, root, source, lookup, paired, observer, a, b)
        verify_end(args, source)
        print("aggregate", fit.exclusive(args.aggregate, result), flush=True)


if __name__ == "__main__":
    main()
