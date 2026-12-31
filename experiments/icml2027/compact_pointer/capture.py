"""Rerun only the authenticated step-10882 timing panel on one CPU thread."""

import json
from pathlib import Path
import sys

import numpy as np
import torch

from donor_65.members import read, require, sha
from scope_mix import capture as c, report
from window_gain import digest

from . import benchmark, rebuild

HERE = Path(__file__).resolve().parent
DESIGN = "1d8eb06db209928005bc76662f2d5952c0ea6df6a3b5c9900a8ae115bd31cc96"
REFERENCE = "671f1e822796d2f03639c550eb5d980a5e8a869121022f9352e71e52e3736cfe"
STEP = 10882
ORDER = ((0, 0), (1, 1), (1, 0), (0, 1))


def identify():
    require(sha(HERE / "DESIGN.md") == DESIGN, "changed compact plan")
    return digest(
        [
            DESIGN,
            c.implementation(),
            *(
                sha(Path(p))
                for p in (__file__, benchmark.__file__, rebuild.__code__.co_filename)
            ),
        ]
    )


def check(j, row, original, native):
    require(
        type(row) is dict and set(row) == {"scores", "comparison"},
        "unexpected compact payload",
    )
    raw, changed, tests = c.decode(j, row["scores"], original)
    scores, flags, _ = native
    require(
        np.array_equal(changed, flags)
        and np.array_equal(raw[:, :, 2:], scores[:, :, 2:])
        and np.array_equal(raw[:, :, 0], scores[:, :, 0]),
        "changed native scores or route",
    )
    # In execution order a common source serves itself and the other recipient.
    outcome = row["comparison"]
    require(
        type(outcome) is dict
        and set(outcome) == {"passed", "views"}
        and type(outcome["passed"]) is bool
        and type(outcome["views"]) is list
        and len(outcome["views"]) == 4
        and all(
            type(v["changed"]) is int and v["changed"] == int(flags[d, t].sum())
            for v, (d, t) in zip(outcome["views"], ORDER, strict=True)
        ),
        "wrong benchmark layout",
    )
    return raw, tests, outcome


def prepare(root, pilot, step, source, expected, source_receipt, dense, dense_receipt):
    require(
        type(step) is int and step == STEP and torch.get_num_threads() == 1,
        "wrong step or thread count",
    )
    original = read(c.HERE / "evidence" / "step-10882.json", REFERENCE)
    link = original["endpoints"][0]["archive"]
    require(
        link["receipt"] == dense_receipt
        and link["binding"]["source"] == expected
        and link["binding"]["source_receipt"] == source_receipt,
        "wrong reference archive",
    )
    ref = c.recover(
        root, pilot, step, source, expected, source_receipt, dense, dense_receipt, True
    )
    require(
        digest(report.compute([ref])) == digest(original), "reference replay failed"
    )
    binding, docs, old, _ = c.authenticate(
        root, pilot, step, source, expected, source_receipt
    )
    require(digest(binding) == digest(link["binding"]), "changed inputs")
    stored, _ = c.prior.snapshot(dense, dense_receipt, True)
    native = [c.decode(j, row, old[j]) for j, row in enumerate(stored[1:])]
    require(
        len(native) == 36
        and len(docs) == 72
        and np.array_equal(np.stack([t[0] for t in native]), ref[1][0]),
        "wrong panel",
    )
    header = dict(
        version="compact-10882-v1",
        design=DESIGN,
        reference=REFERENCE,
        implementation=identify(),
        checkpoint=binding["native"]["checkpoint"],
        dense_receipt=dense_receipt,
        ordered=binding["ordered"],
    )
    return header, docs, old, native


def advance(root, private, header, docs, old, native, rows, chain):
    prior = c.prior
    path = root / "results" / "iterative-v4-f2-s42" / "step-010882.pt"
    net, meta = prior.parent.load(path, header["checkpoint"], prior.CAPS[STEP])
    require(
        meta["cycle"] == 4
        and meta["arm"] == "F2"
        and meta["step"] == STEP
        and meta["seed"] == 42
        and STEP < prior.FIRST
        and not net.training,
        "changed model",
    )
    with (
        torch.inference_mode(),
        torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
    ):
        for j in range(len(rows), 36):
            ids = torch.from_numpy(
                np.stack(
                    [np.frombuffer(d, dtype="<u4") for d in docs[2 * j : 2 * j + 2]]
                ).astype(np.int64)
            )
            raw, _, routes = old[j]
            losses, changed, tests, comparison = benchmark.measure(
                net, ids, raw, routes, audit=j in c.AUDITS
            )
            obj = dict(
                scores=c.encode(j, losses, changed, tests), comparison=comparison
            )
            point = check(j, obj, old[j], native[j])
            file = private / prior.FILES[j + 1]
            prior.parent.custody.emit(file, obj)
            require(
                obj == prior.parent.custody.consume(chain, file), "compact readback"
            )
            rows.append(point)
            print(
                j + 1,
                "pairs complete receipt=" + chain.hexdigest(),
                file=sys.stderr,
                flush=True,
            )


def recover(private, receipt=None, replay=False, **kwargs):
    header, docs, old, native = prepare(**kwargs)
    if not replay:
        private.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not (private / "bind.json").exists():
            require(
                not private.is_symlink()
                and receipt is None
                and not any(private.iterdir()),
                "fresh archive required",
            )
            c.prior.parent.custody.emit(private / "bind.json", header)
    stored, chain = c.prior.snapshot(private, receipt, replay)
    require(digest(stored[0]) == digest(header), "changed benchmark inputs")
    rows = [check(j, r, old[j], native[j]) for j, r in enumerate(stored[1:])]
    if len(rows) < 36:
        require(not replay, "incomplete compact benchmark")
        advance(kwargs["root"], private, header, docs, old, native, rows, chain)
    require(len(rows) == 36, "incomplete panel")
    return dict(binding=header, receipt=chain.hexdigest(), pairs=36), rows, native


def parser():
    cli = c.parser()
    cli.add_argument("--dense", type=Path, required=True)
    cli.add_argument("--dense-receipt", required=True)
    return cli


if __name__ == "__main__":
    torch.set_num_threads(1)
    result, _, _ = recover(**vars(parser().parse_args()))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
