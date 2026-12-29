"""One frozen CPU comparison with authenticated restart at document-pair boundaries."""

from argparse import ArgumentParser
import os
from pathlib import Path
import sys
import time

import torch

from analysis_dev.conditional_cpu import load_cpu
from chain_dev import language, mix
from copy_calibration import fit
from data import check, read, sha
from guarded_counts import review as earlier
from shared_dev import audit, protocol as p
from shared_reader import Stream
from signature_gate import packets

from . import intervals, mass, recheck, scoring


HERE = Path(__file__).resolve().parent
DESIGN = "521e650541d2dd004ba456ce0c172298d15104c34cbb8670ad13fae5d0c247a9"
TRAINING = "8ba6cac172f10b8dff97844d1ea17b37ac4fcc2c7f4f25033e33102dce35fbad"
PARENT = "3c4d7c853a5c0ac31a61d8a9a92f835d2ce86f1d732f68d13b45ab3f9eac46fa"
FILES = ("__init__.py", "mass.py", "scoring.py", "intervals.py", "recheck.py", "worker.py")


def identity():
    parent_review = HERE.parent / "shared_results/text_release.py"
    check(
        parent_review.is_file() and parent_review.resolve() == parent_review,
        "the completed paired text release is required first",
    )
    from shared_results import text_release

    check(Path(text_release.__file__).resolve() == parent_review, "mixed release checker")

    check(
        __debug__
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and not torch.cuda.is_initialized()
        and torch.get_num_threads() == 1
        and sha(HERE / "DESIGN.md") == DESIGN
        and earlier.OUT == TRAINING
        and tuple(p.SIZES) == (4096, 16384)
        and scoring.ARMS == intervals.ARMS
        and p.COUNTS["text"] == 128
        and intervals.SEED == 20261229
        and intervals.DRAWS == 10000,
        "wrong design or environment",
    )
    trained = earlier.load()
    prior = earlier.prior.load()
    check(
        trained["four_negative_limits"] is True
        and trained["source"]["selector"] == fit.audit.ARTIFACT
        and p.digest(packets.identity(fit)) == prior["source"]["previous"],
        "unverified earlier experiment",
    )
    paired = text_release.load()[0]
    text_release.verify(paired)
    info = paired["runs"]["protected"]
    config = p.identity("text", "protected")
    check(
        p.digest(config) == info["source_sha256"] == PARENT
        and info["receipt"] == text_release.SOURCE["protected"][1],
        "unrecognized protected run",
    )
    for key, m in tuple(sys.modules.items()):
        if (
            key.split(".")[0] == "guarded_neural"
            and "tests" not in key.split(".")
            and m is not None
        ):
            path = Path(m.__file__).resolve()
            check(path.parent == HERE and path.name in FILES, "unexpected package")
    return dict(
        protocol="guarded-active-s17-v1",
        kind="text",
        split="development",
        exploratory=True,
        scheduled_training=False,
        eligible_for_nomination=False,
        device="cpu",
        precision="bf16",
        design=DESIGN,
        training=TRAINING,
        selector=fit.audit.ARTIFACT,
        shared_digest=text_release.PAIR,
        shared_receipt=info["receipt"],
        shared_source=PARENT,
        implementation=p.digest({name: sha(HERE / name) for name in FILES}),
        reviewer=p.digest(
            {
                k: sha(HERE.parent / k)
                for k in (
                    "shared_results/public.py",
                    "shared_results/text_release.py",
                    "shared_dev/audit.py",
                    "guarded_counts/review.py",
                    "prefix_counts/review.py",
                )
            }
        ),
    )


def cohort(model, reader, docs, cap, index, records):
    check(
        docs.shape == (2, 16384) and len(records) == 2 and cap in p.SIZES,
        "unaligned development panel",
    )
    seq = torch.tensor(docs[:, -cap:].astype("int64"))
    stream = Stream(model, reader, "protected")
    stream.commit(seq[:, :-256])
    ready = stream.prepare_suffix(seq[:, -256:])
    for i, ref in enumerate(records):
        check(
            p.dev._digest(docs[i, -cap:]) == ref["fingerprint"]
            and p.dev._digest(docs[i, -256:]) == ref["suffix"]
            and ready.pair[i].tolist() == ref["pairs"]
            and int(ready.use[i].sum()) == ref["use_both"]
            and int(ready.changed[i].sum()) == ref["changed_companion"]
            and p.digest(ready.work[i]) == p.digest(ref["work"]),
            "different bank or support",
        )
    arms, counts = mass.adjusted(seq, index, ready, reader)
    gold = seq[:, -256:].reshape(2, 8, 32)
    # The original sealed reference retained document totals, not each slot's weights.
    # Compare all available support summaries with it before neural scoring.
    targets = gold[:, :, :4].flatten(0, 1)
    with torch.autocast("cpu", enabled=False):
        measures = language.contributions(
            ready.mass,
            targets,
            torch.zeros_like(targets, dtype=torch.double),
            ready.top.flatten(0, 1),
        )
        for i, ref in enumerate(records):
            for name in (
                "mass",
                "gold_mass",
                "touched",
                "address_supported",
                "wrong_top",
                "correct_top",
                "miss_penalty",
            ):
                check(
                    measures[name].reshape(2, -1)[i].sum().item() == ref[name],
                    "protected support drift",
                )
    values, winners, error = scoring.score(ready, arms, gold)
    results = [
        scoring.summarize(values[i], winners[i], gold[i, :, :4], records[i], error[i])
        for i in (0, 1)
    ]
    return dict(reverts=counts, results=results)


def reference(parent, source):
    records, seconds = p.open_packet(
        parent, p.identity("text", "protected"), source["shared_receipt"]
    )
    check(seconds > 0 and len(records) == 128, "wrong protected parent")
    return records


def inputs(root, records):
    feed = zip(p.inputs(root, "text"), records, strict=True)
    for i, ((label, args), unit) in enumerate(feed):
        audit.bind(unit, label, args)
        docs, d, j = args
        check(
            label == "text" and 2 * i == 64 * d + j and 0 <= d < 4 and 0 <= j < 64,
            "wrong development order",
        )
        yield i, p.key(label, args), docs, unit["result"]


def aligned(values, index, key, prior):
    check(
        values["unit"] == index
        and values["key"] == key
        and set(values) == {"unit", "key", *intervals.LENGTHS},
        "changed row identity",
    )
    for n in intervals.LENGTHS:
        records = values[n]["results"]
        check(len(records) == 2, "incomplete cohort")
        for sample, ref in zip(records, prior[n], strict=True):
            idle = sample["inactive"]
            check(
                idle == ref["inactive_nll"]
                and len(sample["active"]) == 4
                and abs(idle + sample["active"][0] - ref["native_nll"]) <= 1e-7
                and abs(idle + sample["active"][1] - ref["mixed_nll"]) <= 1e-7,
                "different protected baseline",
            )


def run(args, source):
    check(sha(args.selector) == source["selector"], "changed selector")
    prior = reference(args.parent, source)
    rows = p.payload(args.out, source, resume=args.resume)
    seconds = read(args.out / "progress.json")["seconds"] if args.resume else 0.0
    start = time.monotonic()
    reader = mix.Frozen(args.selector)
    model = load_cpu(args.checkpoint, args.data)
    pin = args.resume
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for i, key, docs, old in inputs(args.data, prior):
            if i < len(rows):
                aligned(rows[i], i, key, old)
                continue
            check(i == len(rows), "incomplete run")
            record = dict(unit=i, key=key)
            for n in p.SIZES:
                record[str(n)] = cohort(model, reader, docs, n, 2 * i, old[str(n)])
            aligned(record, i, key, old)
            rows.append(record)
            pin = p.persist(args.out, source, rows, seconds + time.monotonic() - start)
            print("sealed unit", len(rows), 128, pin, flush=True)
    check(
        source == identity()
        and sha(args.selector) == source["selector"]
        and reference(args.parent, source) == prior,
        "input or source drift",
    )
    final = p.finish(args.out, source, pin)
    p.open_packet(args.out, source, final)
    print("complete", final, flush=True)


def summarize(args, source):
    prior = reference(args.parent, source)
    rows, _ = p.open_packet(args.out, source, args.complete)
    for (i, key, _, old), row in zip(inputs(args.data, prior), rows, strict=True):
        aligned(row, i, key, old)
    result = intervals.summarize(rows)
    checked = recheck.audit(rows, result)
    check(identity() == source and checked == 64, "failed final review")
    value = dict(source=source, receipt=args.complete, verified_intervals=checked, results=result)
    print("aggregate", fit.exclusive(args.aggregate, value), flush=True)


def main():
    os.umask(0o077)
    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("action", choices=("identity", "run", "review"))
    for name in ("data", "parent", "out", "selector", "checkpoint", "aggregate"):
        cli.add_argument("--" + name, type=Path)
    for name in ("expected", "resume", "complete"):
        cli.add_argument("--" + name)
    a = cli.parse_args()
    source = identity()
    if a.action == "identity":
        print(p.digest(source))
        return
    run_phase = a.action == "run"
    paths = (
        a.data,
        a.parent,
        a.out,
        *((a.selector, a.checkpoint) if run_phase else (a.aggregate,)),
    )
    check(
        p.digest(source) == a.expected
        and all(q and q.is_absolute() and q == q.resolve() for q in paths)
        and all(not a.out.is_relative_to(d) for d in (a.parent, a.data, packets.ROOT))
        and a.out.parent.is_dir()
        and a.out.parent.stat().st_uid == os.geteuid()
        and not a.out.parent.stat().st_mode & 0o077,
        "invalid private or release paths",
    )
    if run_phase:
        check(not a.complete and a.aggregate is None, "use a separate process for review")
        run(a, source)
    else:
        check(
            a.complete
            and not a.resume
            and a.selector is a.checkpoint is None
            and all(
                not a.aggregate.is_relative_to(d) for d in (a.data, a.out, a.parent, packets.ROOT)
            )
            and not a.aggregate.parent.stat().st_mode & 0o077
            and a.aggregate.parent.stat().st_uid == os.geteuid(),
            "invalid review",
        )
        summarize(a, source)


if __name__ == "__main__":
    main()
