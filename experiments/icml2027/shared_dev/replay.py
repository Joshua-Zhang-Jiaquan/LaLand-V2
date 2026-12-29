"""Verify two independent CPU receipts and produce a public, case-free comparison."""

import argparse
import os
from pathlib import Path

from chain_dev import language, report
from data import check, read, sha
from ops.controller import save

from . import audit, history, protocol as p, summary


REFERENCE = {
    "text": "b335667e5375508b7d390079750d090d4957f170fd3131351c6022e0f403c43b",
    "generation": "02fe4077a4035a3cfca3db6495ab4b81b3e7866fc7880cc3b93e3b1696d62911",
}


def reference(kind, folder, root, native):
    """Require the original CPU neural measurements on every corresponding scored slot."""
    pin = REFERENCE[kind]
    if kind == "text":
        language.verify(folder, root, pin)
        rows = read(folder / "private.json")
        n = 0
        for cap in map(str, p.SIZES):
            for a, b in zip(native[cap], rows[cap], strict=True):
                check(
                    all(a[k] == b[k] for k in ("fingerprint", "suffix", "native_active")),
                    "lexical baseline text drift",
                )
                n += 1
        check(n == 512, "incomplete lexical text cross-check")
        return dict(document_context_pairs=n, neural_active_sums_equal=True, receipt=pin)
    check(kind == "generation", "bad reference family")
    report.replay(folder, pin, root)
    old = read(folder / "private.json")
    n = 0
    for a, b in zip(native["linked"], old["linked"], strict=True):
        check(
            {k: v for k, v in a.items() if k != "answers"}
            == {k: v for k, v in b.items() if k != "answers"},
            "linked reference mismatch",
        )
        for x, y in zip(a["answers"], b["answers"], strict=True):
            check(x["native"] == y["native"], "linked neural reference drift")
            n += 1
    for a, b in zip(native["single"], old["single"], strict=True):
        check(
            a["identity"] == b["identity"] and a["scores"].keys() == b["scores"].keys(),
            "condition mismatch",
        )
        for name, item in a["scores"].items():
            check(item["native"] == b["scores"][name]["native"], "binding neural reference drift")
            n += 1
    check(n == 752, "incomplete generation cross-check")
    return dict(neural_scores_equal=True, queries=n, receipt=pin)


def replay(root, selector, kind, packets, reference_folder):
    check(set(packets) == set(p.ROUTES) and kind in p.KINDS, "need both routes")
    reader = p.mix.Frozen(selector)
    data = {}
    sources = {}
    counters = {}
    runs = {}
    for route in p.ROUTES:
        folder, pin = packets[route]
        source = p.identity(kind, route)
        sources[route] = source
        rows, seconds = p.open_packet(folder, source, pin)
        validator = audit.query_packet if kind == "generation" else audit.text_packet
        data[route], counters[route] = validator(rows, root, reader, route)
        runs[route] = dict(receipt=pin, wall_seconds=seconds, source_sha256=p.digest(source))
    check(
        sources["native"] == dict(sources["protected"], route="native"),
        "comparison changed additional variables",
    )
    legacy = reference(kind, reference_folder, root, data["native"])
    old = history.original(kind, reference_folder, REFERENCE[kind])
    historical = history.generation if kind == "generation" else history.natural
    comparison = historical(old, data["native"], data["protected"])
    scorer = summary.generation if kind == "generation" else summary.natural
    paired = scorer(data["native"], data["protected"])
    verifier = {
        name: sha(p.ROOT.parent / name)
        for name in (
            "shared_dev/audit.py",
            "shared_dev/summary.py",
            "shared_dev/history.py",
            "shared_dev/replay.py",
            "selector_stability/answers.py",
            "selector_stability/bounds.py",
        )
    }
    return dict(
        protocol=p.VERSION,
        family=kind,
        device="cpu",
        split="development",
        exploratory=True,
        scheduled_training=False,
        source=sources["native"]["software"],
        independent_review=p.digest(verifier),
        runs=runs,
        baseline=legacy,
        historical=comparison,
        work=counters,
        cells=list(summary.CELLS),
        coefficients=summary.EFFECTS,
        draws=language.DRAWS,
        bootstrap_seed=language.SEED,
        results=paired,
    )


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    for field in ("data", "selector", "reference", "out", *p.ROUTES):
        cli.add_argument("--" + field, type=Path, required=True)
    cli.add_argument("--kind", choices=p.KINDS, required=True)
    for route in p.ROUTES:
        cli.add_argument("--" + route + "-receipt", required=True)
    args = cli.parse_args()
    packets = {k: (getattr(args, k), getattr(args, k + "_receipt")) for k in p.ROUTES}
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    check(
        not args.out.exists()
        and not args.out.is_symlink()
        and all(
            not args.out.resolve().is_relative_to(f.resolve())
            for f in (args.reference, args.native, args.protected, args.data)
        ),
        "new external output required",
    )
    value = replay(args.data, args.selector, args.kind, packets, args.reference)
    p.canonical(value)
    save(args.out, value, exclusive=True)
    check(p.canonical(read(args.out)) == p.canonical(value), "verification output changed")
    print("paired", args.kind, sha(args.out))


if __name__ == "__main__":
    main()
