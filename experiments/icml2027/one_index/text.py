"""Paired 4K language losses on the committed 16-document diagnostic."""

import argparse
import json
from pathlib import Path
import sys

import torch

from data import check, sha
from distant_sums.reader import load
from evaluation.development import score_suffix
from shared_text import texts, report, verify
from . import reader
from .development import header


class CommonPrefix:
    """Both models must see exactly the same immutable, previously committed prefix."""

    def __init__(self, model, prefix, state):
        self.model = model
        self.prefix = prefix
        self.state = state
        self.pages = None

    def __getattr__(self, name):
        return getattr(self.model, name)

    def commit(self, prefix):
        check(torch.equal(self.prefix, prefix), "different prompt")
        return self.state

    def prepare(self, *args, **kwargs):
        check(self.pages is None, "repeated preparation")
        result = self.model.prepare(*args, **kwargs)
        self.pages = result[2]
        return result


@torch.inference_mode()
def paired(net, seq):
    alt = reader.view(net)
    prefix = seq[:, :-256]
    prior = net.commit(prefix)
    native = CommonPrefix(net, prefix, prior)
    variant = CommonPrefix(alt, prefix, prior)
    values = []
    for arm in (native, variant):
        values.append(score_suffix(arm, seq, head_off=True)[0])
    different = (native.pages != variant.pages).any(-1)
    if not different.any():
        check(values[0] == values[1], "different losses for the same pages")
    return values, int(different.sum())


@torch.inference_mode()
def run(subset, path, expected):
    verify(subset)
    native, identity = load(path, expected, 16384)
    info = header(identity, expected)
    info["text_adapter"] = sha(Path(__file__))
    records = [[], []]
    changed = 0
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for i, (meta, seq) in enumerate(subset, 1):
            values, edits = paired(native, torch.tensor([seq], dtype=torch.long))
            changed += edits
            for group, metric in zip(records, values, strict=True):
                group.append((meta, metric))
            print(i, "documents scored", file=sys.stderr, flush=True)

    def summary(data):
        on, off = [
            report([(r, v[key]) for r, v in data]) for key in ("nll", "head_off_nll")
        ]
        return dict(**on, copy_off=off)

    return dict(
        split="development",
        registration=info,
        query_blocks=128,
        changed=changed,
        lexical=summary(records[0]),
        conditional=summary(records[1]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("pilot", "primary", "base", "checkpoint"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--expected", required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(
                texts(args.pilot, args.primary, args.base),
                args.checkpoint,
                args.expected,
            ),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
