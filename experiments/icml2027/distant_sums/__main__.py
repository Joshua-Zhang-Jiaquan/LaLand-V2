"""CPU development diagnostic with resumable private rows and public aggregates."""

import argparse
import json
from pathlib import Path
import sys

from . import custody
from .metrics import MODES, contrast, grade, summarize
from .panel import SPANS, check, commitment, families, fingerprint


def replay(folder, panel, pilot, span, *, expected, receipt, run=None, legacy=False):
    check(not legacy or run is None, "legacy records are read-only")
    if run is not None:
        from .reader import read_family

        model, identity = run
        meta = custody.registration(identity, expected, panel, span)
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = folder / "bind.json"
        if not path.exists():
            check(
                not folder.is_symlink()
                and receipt is None
                and not any(folder.glob("*.json")),
                "wrong resume",
            )
            custody.emit(path, meta)
    prior, chain = custody.snapshot(folder, receipt, run is not None)
    header = prior[0]
    if run is None:
        meta = custody.registration(
            header["identity"], expected, panel, span, legacy=legacy
        )
    check(header == meta, "wrong implementation, resume or panel")
    reader = fingerprint(header)
    items = []
    for i, f in enumerate(families(pilot, span), 1):
        key = f.pin()
        name = f"{f.language}-{f.index:02d}.json"
        check(name == custody.NAMES[i], "unexpected family order")
        if i < len(prior):
            raw = prior[i]
        else:
            check(run is not None, "incomplete replay")
            raw = dict(reader=reader, pin=key, rows=read_family(model, f.prefixes))
            raw["binding"] = fingerprint(raw)
        expected_row = dict(reader=reader, pin=key, rows=raw["rows"])
        if not legacy:
            expected_row["binding"] = fingerprint(expected_row)
        check(raw == expected_row, "changed family, reader or response binding")
        score = grade(f, raw["rows"], arm=header["identity"]["arm"])
        if i >= len(prior):
            path = folder / name
            custody.emit(path, raw)
            check(custody.consume(chain, path) == raw, "family readback failed")
            print(
                f"{i} families completed receipt={chain.hexdigest()}",
                file=sys.stderr,
                flush=True,
            )
        items.append(dict(language=f.language, index=f.index, pin=key, score=score))
    result = summarize(items, panel)
    result.update(
        identity=header["identity"],
        span=span,
        receipt=chain.hexdigest(),
        implementation=header.get("implementation", custody.LEGACY),
    )
    result["paired_interventions"] = {k: contrast(items, items, k) for k in MODES[1:]}
    return result, items


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["pin", "run", "replay", "regrade-241872d"])
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--span", type=int, choices=SPANS, default=16384)
    p.add_argument("--panel")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--expected")
    p.add_argument("--receipt")
    p.add_argument("--private", type=Path)
    p.add_argument("--base", type=Path)
    p.add_argument("--base-expected")
    p.add_argument("--base-receipt")
    a = p.parse_args()
    if a.action == "pin":
        print(commitment(a.pilot, a.span))
        return
    legacy = a.action == "regrade-241872d"
    check(
        custody.valid_pin(a.panel) and a.private and custody.valid_pin(a.expected),
        "panel, private path and checkpoint pin required",
    )
    if a.base:
        check(
            custody.valid_pin(a.base_expected) and custody.valid_pin(a.base_receipt),
            "untrusted base",
        )
    run = None
    if a.action == "run":
        from .reader import load

        check(a.checkpoint, "checkpoint required")
        run = load(a.checkpoint, a.expected, a.span)
        check(a.panel == commitment(a.pilot, a.span), "wrong panel")
    else:
        check(
            not a.checkpoint and custody.valid_pin(a.receipt),
            "trusted receipt required for replay",
        )
    result, items = replay(
        a.private,
        a.panel,
        a.pilot,
        a.span,
        expected=a.expected,
        receipt=a.receipt,
        run=run,
        legacy=legacy,
    )
    if a.base:
        base, other = replay(
            a.base,
            a.panel,
            a.pilot,
            a.span,
            expected=a.base_expected,
            receipt=a.base_receipt,
            legacy=legacy,
        )
        x, y = result["identity"], base["identity"]
        check(
            (x["arm"], y["arm"]) in (("F2", "F1"), ("H2", "H1"))
            and all(
                x[k] == y[k]
                for k in ("seed", "step", "cycle", "release", "positions", "source")
            )
            and x["checkpoint"] != y["checkpoint"]
            and result["implementation"] == base["implementation"],
            "wrong paired roles",
        )
        result.update(
            baseline=y,
            baseline_receipt=base["receipt"],
            paired_models=contrast(items, other),
        )
    print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
