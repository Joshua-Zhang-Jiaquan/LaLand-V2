"""Collect a private matched dual-pointer archive, resuming only a witnessed prefix."""

import argparse
from base64 import b64decode, b64encode
import json
from pathlib import Path
import sys

import numpy as np
import torch

from donor_65.members import require, sha
from pointer_posterior import probability
import scope_pages
from source_131 import run as prior
import source_131_verify as verify
from window_gain import digest

from . import observation

HERE = Path(__file__).resolve().parent
DESIGN = "3e427042cee12b222e5142d9b7d6ebe99a88b064ad6c9c79f7c19b84c4de7086"
AUDITS = (0, 3)
SHAPE = (2, 2, 4, 8, 32)
LIMITS = dict(probability_error=1e-12, norm_error=1e-12, nats_error=2e-5)


def implementation():
    require(sha(HERE / "DESIGN.md") == DESIGN, "changed design")
    paths = [
        __file__,
        observation.__file__,
        observation.ptr.__file__,
        observation.scoring.__file__,
        probability.__file__,
        verify.__file__,
        verify.endpoint.__code__.co_filename,
        scope_pages.__file__,
        scope_pages.lexical.__file__,
        observation.bind.__code__.co_filename,
        observation.addresses.__code__.co_filename,
        prior.parent.custody.__file__,
        prior.parent.load.__code__.co_filename,
    ]
    return digest([DESIGN] + [sha(Path(path)) for path in paths])


def encode(j, raw, masks, audits):
    require(
        raw.shape == SHAPE and raw.dtype == np.float64 and masks.dtype == np.bool_,
        "wrong payload",
    )
    return dict(
        index=j,
        likelihood=b64encode(raw.astype("<f8", copy=False).tobytes()).decode("ascii"),
        changed=masks.tolist(),
        audits=audits,
    )


def decode(j, row, original):
    require(
        type(row) is dict
        and set(row) == {"index", "likelihood", "changed", "audits"}
        and type(row["index"]) is int
        and row["index"] == j
        and 0 <= j < 36
        and type(row["likelihood"]) is str
        and len(row["likelihood"]) == 43692,
        "misplaced measurement",
    )
    raw = np.frombuffer(
        b64decode(row["likelihood"], validate=True), dtype="<f8"
    ).reshape(SHAPE)
    changed = np.asarray(row["changed"])
    loss, flags, _ = original
    require(
        np.isfinite(raw).all()
        and raw.min() >= 0
        and changed.dtype == np.bool_
        and changed.shape == (2, 2, 8)
        and np.array_equal(changed, flags[:, [2, 5]]),
        "invalid scores or addresses",
    )
    require(
        np.array_equal(raw[:, :, 0][~changed], raw[:, :, 1][~changed]),
        "unequal scores on matching pages",
    )
    for k, c in enumerate((4, 11)):
        require(
            np.array_equal(raw[:, k, 2:], loss[:, c : c + 2]),
            "reference score mismatch",
        )
    audits = row["audits"]
    require(
        type(audits) is list and len(audits) == (4 if j in AUDITS else 0), "audit count"
    )
    for a in audits:
        require(
            type(a) is dict
            and set(a)
            == set(LIMITS)
            | {"dense_positions", "mutations_checked", "verified_primary"}
            and a["verified_primary"] is True
            and type(a["mutations_checked"]) is int
            and a["mutations_checked"] == 1
            and type(a["dense_positions"]) is int
            and a["dense_positions"] == 32
            and all(
                type(a[k]) is float and 0 <= a[k] < bound for k, bound in LIMITS.items()
            ),
            "failed dense or causal check",
        )
    return raw, changed, audits


def authenticate(root, pilot, step, source, expected, source_receipt):
    evidence = prior.HERE / "evidence"
    prior_report = evidence / f"step-{step}.json"
    metadata, scores = verify._read(source, prior_report, expected, source_receipt)
    header, docs, _, _ = prior.attach(
        root, pilot, step, evidence / f"f2-{step}.json", metadata["binding"]["profile"]
    )
    require(digest(header) == digest(metadata["binding"]), "changed reference reader")
    originals, _ = prior.snapshot(source, source_receipt, True)
    old = []
    for j, row in enumerate(originals[1:]):
        raw, flags, orders = prior.decode(j, row)
        old.append((raw.reshape(2, 18, 8, 32), flags, orders))
    short = scores["live_short"]
    require(
        len(old) == 36 and np.array_equal(np.stack([t[0][:, 0] for t in old]), short),
        "incomplete reference",
    )
    binding = dict(
        version="scope-mix-v1",
        design=DESIGN,
        implementation=implementation(),
        source=expected,
        source_receipt=source_receipt,
        native=header,
        ordered=metadata["ordered"],
    )
    return binding, docs, old, short


def append(root, folder, binding, docs, old, rows, chain):
    h = binding["native"]
    step = h["step"]
    path = root / "results" / "iterative-v4-f2-s42" / f"step-{step:06d}.pt"
    net, saved = prior.parent.load(path, h["checkpoint"], prior.CAPS[step])
    require(
        saved["cycle"] == 4
        and saved["arm"] == "F2"
        and saved["step"] == step
        and saved["seed"] == 42
        and step < prior.FIRST
        and not net.training,
        "wrong checkpoint",
    )
    with (
        torch.inference_mode(),
        torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
    ):
        for j in range(len(rows), len(old)):
            ids = torch.from_numpy(
                np.stack(
                    [np.frombuffer(d, dtype="<u4") for d in docs[2 * j : 2 * j + 2]]
                ).astype(np.int64)
            )
            raw, flags, routes = old[j]
            values = observation.measure(net, ids, raw, routes, audit=j in AUDITS)
            record = encode(j, *values)
            result = decode(j, record, old[j])
            file = folder / prior.FILES[j + 1]
            prior.parent.custody.emit(file, record)
            require(
                record == prior.parent.custody.consume(chain, file), "changed write"
            )
            rows.append(result)
            print(
                j + 1,
                "pairs complete receipt=" + chain.hexdigest(),
                file=sys.stderr,
                flush=True,
            )


def recover(
    root,
    pilot,
    step,
    source,
    expected,
    source_receipt,
    private,
    receipt=None,
    replay=False,
):
    require(
        type(step) is int and step in prior.STEPS and torch.get_num_threads() == 1,
        "wrong endpoint or CPU thread count",
    )
    binding, docs, old, short = authenticate(
        root, pilot, step, source, expected, source_receipt
    )
    if not replay:
        private.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not (private / "bind.json").exists():
            require(
                not private.is_symlink()
                and receipt is None
                and not any(private.iterdir()),
                "fresh archive required",
            )
            prior.parent.custody.emit(private / "bind.json", binding)
    stored, chain = prior.snapshot(private, receipt, replay)
    require(digest(stored[0]) == digest(binding), "changed binding")
    rows = [decode(j, r, old[j]) for j, r in enumerate(stored[1:])]
    if len(rows) < len(old):
        require(not replay, "incomplete replay")
        append(root, private, binding, docs, old, rows, chain)
    raw, changed, tests = zip(*rows, strict=True)
    audits = sum(tests, [])
    witness = dict(
        binding=binding,
        receipt=chain.hexdigest(),
        pairs=len(rows),
        histories=4 * len(rows),
        decoder_calls=4 * len(rows),
        vocabulary_tiles=16 * len(rows),
        projected=1024 * len(rows),
        native_terms=2048 * len(rows),
        dense_positions=sum(t["dense_positions"] for t in audits),
        mutations=sum(t["mutations_checked"] for t in audits),
        maxima={k: max(t[k] for t in audits) for k in LIMITS},
    )
    return witness, (np.stack(raw), short, np.stack(changed))


def parser():
    p = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("root", "pilot", "private", "source"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--step", type=int, choices=prior.STEPS, required=True)
    p.add_argument("--expected", required=True)
    p.add_argument("--source-receipt", required=True)
    p.add_argument("--receipt")
    p.add_argument("--replay", action="store_true")
    return p


if __name__ == "__main__":
    torch.set_num_threads(1)
    verified, _ = recover(**vars(parser().parse_args()))
    print(json.dumps(verified, sort_keys=True, indent=2, allow_nan=False))
