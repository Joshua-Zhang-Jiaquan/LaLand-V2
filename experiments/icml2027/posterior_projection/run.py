"""Extend the reviewed CPU-only replay and require its original report to match."""

from argparse import ArgumentParser
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from confirmation_training.binding import bind
from mass_floor import run as prior
from restart_audit import check, digest, file_hash, read
from . import analysis

HERE = Path(__file__).resolve().parent
DESIGN = "2f0ce23d767d1004e7221f61f98164265da5b25fbb30bbc2c06335dd45541d65"
TRAINING = "74d88313054d2ba8373b6b3b1ae8fb119eb2e66914b60e56e20f82310a20bc98"


def modules():
    return {
        name: file_hash(HERE / name) for name in ("reader.py", "analysis.py", "run.py")
    }


class Paired:
    """Capture only the selected stream from the frozen replay order."""

    def __init__(self, development):
        self.dev = development
        self.calls = 0
        self.collected = []
        self.scratch = []

    def episode(self, postings, cut, ids, base, *, filtered=False):
        out = prior.scoring.episode(postings, cut, ids, base, filtered=filtered)
        check(filtered == (not self.dev), "wrong panel")
        # Within each recipient, the original source loops are
        #   2 widths x 3 index views on development, and
        #   2 checkpoints x 2 widths x (intact, exchanged) on training.
        channel = self.calls % (6 if self.dev else 8)
        self.calls += 1
        if channel in ((0, 1, 2) if self.dev else (4, 5)):
            expected = (262144, 131328, 262144)[channel] if self.dev else 131072
            check(
                len(ids) == expected
                and cut == (expected - 4096 if self.dev else 65280),
                "misordered input",
            )
            self.scratch.append(analysis.score(postings, cut, ids, base, out[0]))
            if len(self.scratch) == (3 if self.dev else 2):
                if not self.dev:
                    self.scratch.insert(1, analysis.blocked_view(self.scratch[0]))
                self.collected.append(self.scratch)
                self.scratch = []
        return out

    def finish(self, old):
        check(
            self.calls == (240 if self.dev else 576) and not self.scratch,
            "unexpected replay count",
        )
        result = analysis.aggregate(self.collected, development=self.dev)
        ref = (
            old["results"]["short"] if self.dev else old["results"]["11394"]["neural65"]
        )
        for key in ("buffer", "cap", "proposal", "uncapped"):
            for view, row in result["levels"][key].items():
                risk = ref["risk"][key][view]
                check(
                    abs(row["nll"] - ref["levels"][key][view]["mean"]) < 1e-11
                    and abs(row["worst"] - risk["max_interval"]) < 1e-11
                    and row["above"] == risk["intervals_above_cap"],
                    "previous panel or control changed",
                )
        return result


def replay(*, development, verified, expected, **kwargs):
    check(file_hash(HERE / "DESIGN.md") == DESIGN, "changed design")
    code = modules()
    if not development:
        check(expected == TRAINING, "wrong training replay")
    old = read(verified, expected)
    check(
        old["arm"] == "F2"
        and old["seed"] == 42
        and old["eligible_for_selection"] is False
        and old["panel"]
        == ("constructed_development" if development else "scheduled_training")
        and old["code"] == prior.sources(),
        "parent report or sources changed",
    )
    probe = Paired(development)
    scoring = SimpleNamespace(**{**vars(prior.scoring), "episode": probe.episode})
    fn = prior.evaluate_development if development else prior.evaluate_training
    replica = bind(fn, scoring=scoring)(**kwargs)
    check(digest(replica) == digest(old), "failed to reproduce prior report")
    result = probe.finish(old)
    check(
        code == modules() and file_hash(HERE / "DESIGN.md") == DESIGN, "replay changed"
    )
    return dict(
        design=DESIGN,
        code=code,
        previous=expected,
        panel=old["panel"],
        step=11650 if development else 11394,
        arm="F2",
        seed=42,
        eligible_for_selection=False,
        ordered=old["ordered"],
        results=result,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = ArgumentParser(allow_abbrev=False)
    for item in ("root", "pilot", "verified"):
        parser.add_argument("--" + item, type=Path, required=True)
    parser.add_argument("--expected", required=True)
    modes = parser.add_subparsers(required=True)
    train = modes.add_parser("training", allow_abbrev=False)
    train.set_defaults(development=False)
    train.add_argument("--archive", type=Path, nargs=2, required=True)
    dev = modes.add_parser("development", allow_abbrev=False)
    dev.set_defaults(development=True)
    for item in ("private", "archive", "receipt", "boundary", "chain", "pin"):
        dev.add_argument(
            "--" + item,
            type=Path if item in ("private", "archive") else str,
            required=True,
        )
    print(
        json.dumps(
            replay(**vars(parser.parse_args())),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
