"""Replay both registered text parents in original two-row batches. Seal each unit."""

from argparse import ArgumentParser, Namespace
from pathlib import Path
import os
import time

import torch

from data import check, read, sha
from direct_match import worker as w
from shared_dev import protocol as p
from . import packet

HERE = Path(__file__).resolve().parent
TEXT = "67f5c756395df36e3b3fdf78af9efb2a0500b558bedef18463bcaf8eaef6e973"
MODULES = ("__init__.py", "packet.py", "worker.py")


def identity():
    prior = w.identity("text")
    original = prior[0]
    check(
        p.digest(original) == TEXT and set(f.name for f in HERE.glob("*.py")) == set(MODULES),
        "different comparison",
    )
    return (
        dict(
            version="s17-fallback-block-repetition-v1",
            kind="text",
            device="cpu",
            split="development",
            original=original,
            implementation=p.digest({name: sha(HERE / name) for name in MODULES}),
        ),
        prior,
    )


def validate(args, original):
    run = args.mode == "run"
    inventory = args.mode == "inventory"
    check(
        (args.out is None) == inventory
        and (args.aggregate is None) == run
        and (args.complete is not None) == (args.mode == "review")
        and (args.resume is None or run),
        "invalid action or names",
    )
    if not inventory:
        dest = args.out
        check(
            dest.is_absolute()
            and dest == dest.resolve()
            and not dest.is_symlink()
            and w.parent.owner(dest.parent)
            and not dest.is_relative_to(HERE.parents[2])
            and all(not dest.is_relative_to(f) for f in (args.native, args.protected, args.data))
            and (
                (not dest.exists() and run and not args.resume)
                or ((not run or args.resume) and w.parent.owner(dest))
            ),
            "invalid private directory",
        )
        if args.aggregate is not None:
            check(not args.aggregate.is_relative_to(dest), "separate aggregate and proof")
    # Use the same parent read and destination checks for the prospective next file.
    target = (
        args.aggregate if not run else (args.out if not args.resume else args.out / "complete.json")
    )
    previous = Namespace(
        **dict(
            vars(args),
            aggregate=target,
            kind="text",
            expected=p.digest(original),
            action="analyze",
            out=None,
            resume=None,
            complete=None,
        )
    )
    return previous, w.parent.preflight(previous, original)


def record(args, source, root, observer, native, protected, flags):
    rows = p.payload(args.out, source, resume=args.resume)
    engine = w.text.Blocks(args.checkpoint, root, observer, native, protected)
    seconds = read(args.out / "progress.json")["seconds"] if args.resume else 0.0
    start = time.monotonic()
    for k, row in enumerate(rows):
        packet.check_unit(native, protected, flags, k, row)
        check(engine.error <= row["max_error"], "nonmonotone error")
        engine.error = row["max_error"]
    pin = args.resume
    for i in range(len(rows), 128):
        rows.append(packet.measure(native, protected, flags, i, engine))
        pin = p.persist(args.out, source, rows, seconds + time.monotonic() - start)
        print("sealed unit", len(rows), 128, pin, flush=True)
    packet.Stored(native, protected, flags, rows)
    return pin


def main():
    os.umask(0o077)
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("mode", choices=("identity", "run", "inventory", "review"))
    for k in ("expected", "resume", "complete"):
        parser.add_argument("--" + k)
    for k in (
        "aggregate",
        "out",
        "checkpoint",
        "data",
        "gate-a",
        "gate-b",
        "selector",
        "native",
        "protected",
    ):
        parser.add_argument("--" + k, type=Path)
    args = parser.parse_args()
    source, (base, original, prior, lookup, paired, training) = identity()
    if args.mode == "identity":
        print(p.digest(source))
        return
    check(args.expected == p.digest(source), "unexpected repetition release")
    previous, root = validate(args, original)
    with torch.inference_mode():
        observer, a, b = w.parent.reproduce(previous, root, lookup, paired, training)
        flags = w.decisions.natural(root, observer, a, b)
        work = packet.inventory(flags, prior)
        print("verified all 4096 text decisions", flush=True)
        if args.mode == "inventory":
            result = dict(source=source, inventory=work)
        elif args.mode == "run":
            pin = record(args, source, root, observer, a, b, flags)
        else:
            rows, _ = p.open_packet(args.out, source, args.complete)
            replay = packet.Stored(a, b, flags, rows)
            scores = w.text.apply(a, b, flags, replay)
            w.reconcile(scores, prior, "text")
            execution = replay.summary()
            check(
                execution["matched_parent_batches"]
                == sum(v["paired_batches"] for v in work.values()),
                "execution count",
            )
            result = dict(source=base, results=scores, execution=execution)
        w.parent.verify_end(previous, original)
        check(identity()[0] == source, "different implementation")
        if args.mode == "run":
            seal = p.finish(args.out, source, pin)
            p.open_packet(args.out, source, seal)
            print("complete", seal, flush=True)
        else:
            print("aggregate", w.fit.exclusive(args.aggregate, result), flush=True)


if __name__ == "__main__":
    main()
