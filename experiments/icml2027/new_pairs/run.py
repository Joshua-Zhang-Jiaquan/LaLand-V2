"""Run the frozen three-bank comparison on the registered development histories."""

from argparse import ArgumentParser
from math import fsum
from pathlib import Path
import sys

import numpy as np

from interrupted.run import panel
from interrupted.schedule import audit, plan
from short_report_262 import require
from vote_state import wire

from . import COPY_BYTES, header, parent, report, validate
from .oracle import Scan, proof
from .state import Bank


def episode(signal, ids, recent, controls):
    bank, check = signal
    current = bank.start(controls)
    records, lengths, scans, seen = [], [], [], []
    require(len(ids) == 4096 and len(recent) == 256 and bank.copies.nbytes ==
            4*bank.pages*(12288+12284), "bad episode")
    for t in range(256):
        pos = 3840+t
        context = ids[pos-16:pos]
        prediction = current.read(context)
        # The selected support and every prior are now fixed.
        y = int(ids[pos])
        record, current = prediction.observe(y, float(recent[t]))
        seen.append(check.verify(context, y, prediction, record))
        lengths.append(prediction.length)
        scans.append(prediction.scanned)
        records.append(record)
    require(current.step == 256, "unfinished trajectory")
    checks = proof(records, lengths)
    mean = lambda key: fsum(getattr(o, key) for o in records)/256.
    cells = dict(state=mean("state"), base=mean("base"))
    if not controls:
        return cells, checks, None
    cells.update(pooled=mean("pooled"), disabled=mean("disabled"))
    require(bank.copies.nbytes == COPY_BYTES, "incorrect primary copy size")
    gain = [r.base-r.state for r in records]
    both = list(zip(gain, seen, strict=True))
    costs = dict(size=bank.copies.nbytes+bank.types.nbytes, scanned=sum(scans), peak=max(scans),
                 lengths=[lengths.count(k) for k in (0, 4, 8, 16)],
                 eligible=sum(r.owner is not None for r in records), repeated=sum(seen),
                 strict_repeat=sum(v > 1.e-12 for v, s in both if s),
                 on_repeat=fsum(v for v, s in both if s), elsewhere=fsum(v for v, s in both if not s))
    return cells, checks, costs


def _bank(pages):
    return Bank.build(pages), Scan(pages)


def _costs(data, checks):
    require(len(data) == 240 and len(checks) == 720, "wrong work roster")
    sums = ("scanned", "repeated", "strict_repeat", "eligible")
    return dict(peak_bytes=max(d["size"] for d in data), total_bytes=sum(d["size"] for d in data),
                peak=max(d["peak"] for d in data), checks=np.max(checks, axis=0).tolist(),
                lengths=np.sum([d["lengths"] for d in data], axis=0).tolist(),
                **{k: sum(d[k] for d in data) for k in sums},
                **{k: fsum(d[k] for d in data)/61440 for k in ("on_repeat", "elsewhere")})


def run(**kwargs):
    source = header()
    splits, donors, pin = plan()
    require(pin == source["parent"]["assignment"] and np.__version__ == source["parent"]["numpy"],
            "wrong assignment or NumPy")
    histories, native, recent = panel(**kwargs)
    rows, work, proofs = [], [], []
    for pair, bank in enumerate(donors):
        first = 2*pair
        distractors = tuple(histories[j][:12288] for j in bank)
        remove = _bank(distractors)
        sides = tuple(_bank((histories[j][:12288], *distractors)) for j in (first, first+1))
        for k in (0, 1):
            i = first+k
            ids = histories[i][-4096:]
            row, a, c = episode(sides[k], ids, recent[i], True)
            off, b, _ = episode(remove, ids, recent[i], False)
            swap, d, _ = episode(sides[1-k], ids, recent[i], False)
            proofs.extend((a, b, d))
            work.append(c)
            row.update(removed=off["state"], removed_base=off["base"],
                       exchange=swap["state"], exchange_base=swap["base"],
                       native=float(native[i].mean()), recent=float(recent[i].mean()))
            rows.append(row)
        del sides, remove
        if len(rows) % 20 == 0:
            print(len(rows), "new-pair histories verified", file=sys.stderr, flush=True)
    flags, overlaps = audit(histories)
    require(overlaps == parent()["overlap"] and header() == source, "changed sources")
    def family(names, reducer):
        losses = np.array([[row[k] for k in names] for row in rows], np.float64)
        return reducer(losses, splits, flags)
    return validate(dict(source=source, state=family(report.STATE, report.state_summary),
                         copy=family(report.COPY, report.copy_summary), work=_costs(work, proofs)))


if __name__ == "__main__":
    cli = ArgumentParser(allow_abbrev=False, description=__doc__)
    for name in ("root", "pilot", "endpoint", "private", "shared", "primary", "base"):
        cli.add_argument("--"+name, type=Path, required=True)
    cli.add_argument("--receipt", required=True)
    sys.stdout.buffer.write(wire(run(**vars(cli.parse_args()))))
