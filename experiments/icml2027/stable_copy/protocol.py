"""Authenticated observations and qualification for the separate CPU scoring path."""

import base64
import math
from pathlib import Path
import sys

import numpy as np
import torch

from architecture import copy_read
from confirmation_training.binding import bind
from copy_late import fit
from copy_numerics import __main__ as failed
from copy_state import check, dense
from distant_sums import custody
from donor_65.members import sha, read
from remote_cues import __main__ as archive
from window_gain import digest
from . import LIMIT, TILE, score

HERE = Path(__file__).parent
PARENT = "1abbba4d74fb35b3b420c2e8e45af463244e1c4132e1da91f5679d4b7970b48a"
original = fit.baseline
FILES = original.FILES
snapshot = bind(archive.snapshot, FILES=FILES)
ERRORS = ("target", "dense", "mutual", "original")


def registration():
    fingerprint = digest(
        [
            sha(Path(p))
            for p in (
                HERE / "DESIGN.md",
                HERE / "__init__.py",
                __file__,
                score.__file__,
                copy_read.__file__,
                dense.__file__,
                failed.__file__,
            )
        ]
    )
    return dict(
        fit.registration(),
        version="stable-copy-cpu-training-v1",
        arithmetic=fingerprint,
        group=TILE,
        criterion=LIMIT,
        diagnostic=PARENT,
    )


def validate(record):
    check(
        set(record) == {*ERRORS, "original_exceedances"}
        and all(
            type(record[k]) is float and math.isfinite(record[k]) and record[k] >= 0
            for k in ERRORS
        )
        and type(record["original_exceedances"]) is int
        and 0 <= record["original_exceedances"] <= 256
        and (record["original_exceedances"] > 0) == (record["original"] > 0.0002),
        "bad error accounting",
    )


def parse(i, packet, prefix, stop):
    check(set(packet) == {"reference", "diagnostic"}, "invalid entry")
    diagnostic = packet["diagnostic"]
    validate(diagnostic)
    # The reference archive's max-error field tracks the new path only.
    raw = packet["reference"]
    check(
        set(raw) == {"ordinal", "error", "payload"}
        and type(raw["ordinal"]) is int
        and raw["ordinal"] == i
        and type(raw["error"]) is float,
        "misordered record",
    )
    payload = base64.b64decode(raw["payload"], validate=True)
    check(len(payload) == 3 * 8 * 32 * 8, "incorrect record size")
    data = np.frombuffer(payload, dtype="<f8").reshape(3, 8, 32)
    original.Record(*data)
    bound = raw["error"]
    if i < len(prefix):
        check(
            prefix[i][0].tobytes() == data.tobytes()
            and prefix[i][1] == diagnostic["original"],
            "original prefix changed",
        )
    elif i == len(prefix):
        check(
            stop["maximum"] == diagnostic["original"] > 0.0002
            and stop["exceeding"] == diagnostic["original_exceedances"],
            "failed to reproduce old stop",
        )
    check(bound == max(diagnostic[k] for k in ERRORS[:3]), "mismatched bound")
    return data, diagnostic


def summarize(rows):
    check(len(rows) > 0, "no observations")
    for record in rows:
        validate(record)
    peak = {k: max(r[k] for r in rows) for k in ERRORS}
    return dict(
        records=len(rows),
        targets=256 * len(rows),
        maximum=peak,
        original_exceedances=sum(r["original_exceedances"] for r in rows),
        original_records_over=sum(r["original"] > 0.0002 for r in rows),
        eligible=all(peak[k] <= LIMIT for k in ERRORS[:3]),
    )


def resolve(observed, header, receipt):
    check(len(observed) == 512, "incomplete observations")
    logs = [item[1] for item in observed]
    numerical = dict(
        all=summarize(logs),
        prefix=summarize(logs[:103]),
        stopped=summarize(logs[103:104]),
        remainder=summarize(logs[104:]),
    )
    report = dict(
        binding=header,
        receipt=receipt,
        numerical=numerical,
        results=None,
        eligible_audit=False,
    )
    if numerical["all"]["eligible"] and numerical["remainder"]["eligible"]:
        results = original.analyze(*original.group(observed))
        full = results["effects"]["16K"]["all"]
        report.update(
            results=results,
            eligible_audit=all(
                full[k]["ci95"][0] > 0 for k in ("C_minus_D", "A_minus_D")
            ),
        )
    return report


def before(failed_private):
    diagnostic = read(failed.HERE / "evidence/step-8834.json", PARENT)
    prefix, _ = original.saved(
        failed_private, failed.RECEIPT, False, fit.registration()
    )
    check(
        diagnostic["original_failed"]
        and diagnostic["receipt"] == failed.RECEIPT
        and len(prefix) == failed.STOP == 103,
        "mismatched stopped chain",
    )
    return prefix, diagnostic["stopped"]["deployed"]


def collect(root, pilot, failed_private, private, receipt=None, replay=False):
    prefix, stop = before(failed_private)
    batches, identity = original.training.sample(pilot)
    check(
        identity == original.DATA and private.resolve() != failed_private.resolve(),
        "training input changed",
    )
    header = registration()
    if not replay:
        private.mkdir(exist_ok=True, parents=True, mode=0o700)
        if not (private / "bind.json").exists():
            check(
                receipt is None
                and not private.is_symlink()
                and not any(private.iterdir()),
                "new store required",
            )
            custody.emit(private / "bind.json", header)
    rows, chain = snapshot(private, receipt, replay)
    check(rows[0] == header, "different numerical implementation")
    data = [parse(i, x, prefix, stop) for i, x in enumerate(rows[1:])]
    if len(data) < 512:
        check(not replay, "short replay")
        model = fit.reader(root)
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            for i in range(len(data), 512):
                packet, j, width = original.CASES[i]
                x = torch.from_numpy(
                    batches[packet][j : j + 1, -width:].astype(np.int64)
                )
                stats, diagnostic = score.observe(model, x)
                peak = max(diagnostic[k] for k in ERRORS[:3])
                item = dict(
                    reference=original.pack(i, stats, peak), diagnostic=diagnostic
                )
                parse(i, item, prefix, stop)
                dest = private / FILES[i + 1]
                custody.emit(dest, item)
                saved = custody.consume(chain, dest)
                check(item == saved, "failed to retain measures")
                data.append(parse(i, saved, prefix, stop))
                print(
                    i + 1,
                    "scores complete receipt=" + chain.hexdigest(),
                    file=sys.stderr,
                    flush=True,
                )
    return resolve(data, header, chain.hexdigest()), data
