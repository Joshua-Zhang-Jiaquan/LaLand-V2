"""Separate historical, verification-only replay for the 4K common-text panel."""
from argparse import ArgumentParser
from pathlib import Path

from backoff_shared import run as frozen, analysis
from confirmation_training.binding import bind

from . import encode
from .run import replay
from .trace import ordinary


def compute(lib, counts, **paths):
    evaluate = bind(analysis.evaluate, postings=ordinary(lib,counts))
    return bind(frozen.run, evaluate=evaluate)(**paths)


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    for k in ("pilot","primary","base-dir","archive","overlay"):
        parser.add_argument("--"+k,type=Path,required=True)
    print(encode(replay("backoff_shared",compute,**vars(parser.parse_args()))).decode(), end="")
