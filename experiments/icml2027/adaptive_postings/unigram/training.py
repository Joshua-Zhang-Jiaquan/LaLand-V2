"""Same verified training replay and branch classifications, with unigram restoration."""

import argparse
import json
from pathlib import Path

import torch

from confirmation_training.binding import bind

from .. import training as base
from . import VERSION
from .lookup import rerank

decide = torch.no_grad()(bind(base.decide.__wrapped__, rerank=rerank))
classify = base.classify


def _record(task, support, native, direct, final, attempted, redirected):
    row = base._record(task, support, native, direct, final, attempted, redirected)
    # The gate is necessary for the original redirect rule. Its result on
    # a bypass was therefore the direct pair. On attempts both rules agree.
    current = row["conditional_all_required_top2"]
    former = current if attempted else row["direct46_all_required_top2"]
    row.update(
        one_index_implied_hits=former,
        restoration_gain=int(current > former),
        restoration_loss=int(current < former),
        failed_gain=int(attempted and not redirected and row["conditional_only"]),
        failed_loss=int(attempted and not redirected and row["lexical_only"]),
        redirected_gain=int(redirected and row["conditional_only"]),
        redirected_loss=int(redirected and row["lexical_only"]),
    )
    return row


def verify(observed, baseline):
    base.verify(observed, baseline)
    for tasks in observed.values():
        for row in tasks.values():
            base.frozen._check(
                row["one_index_implied_hits"] + row["restoration_gain"] - row["restoration_loss"]
                == row["conditional_all_required_top2"]
                and row["restoration_gain"] + row["restoration_loss"] <= row["restored"]
                and row["conditional_only"] == row["failed_gain"] + row["redirected_gain"]
                and row["lexical_only"] == row["failed_loss"] + row["redirected_loss"]
            )


measure = bind(base.measure, decide=decide, _record=_record)
_replay = bind(base._replay, measure=measure, verify=verify)
run = bind(base.run, VERSION=VERSION, _replay=_replay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--training-root", type=Path, required=True)
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(parser.parse_args().training_root), sort_keys=True, indent=2, allow_nan=False
        )
    )
