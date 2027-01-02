"""Use the authenticated historical replay. Only the anonymous aggregate goes to stdout."""
from argparse import ArgumentParser
from pathlib import Path
import sys
from types import SimpleNamespace

from confirmation_training.binding import bind
from ordinary_backoff import check, score, wire
from ordinary_backoff.run import collect as original

from .measure import observer
from .schema import header, parent
from .stats import summarize
from .table import verify


def collect(**kwargs):
    old = parent()
    check(kwargs["receipt"]==old["terms"], "wrong term receipt")
    records = []
    # All positions, crops, partner IDs, controls and archive checks stay with the parent.
    tapped = SimpleNamespace(roster=score.roster, one=observer(records))
    replay = bind(original,score=tapped)(**kwargs)
    check(wire(replay)==wire(old), "changed original result")
    return verify(dict(header(old), **summarize(records)))


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False, description=__doc__)
    for k in ("root","pilot","endpoint","private","shared","primary","base"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--receipt",required=True)
    sys.stdout.buffer.write(wire(collect(**vars(p.parse_args()))))
