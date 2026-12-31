"""Reopen a verified private prefix of paired reader and copy-disabled scores."""

import argparse
import json
import math
from pathlib import Path
import sys

import torch

from data import check, sha
from distant_sums import custody
from distant_sums.reader import load
from evaluation import development as scoring
from evaluation.long_context import digest
from . import PANEL, texts, report, verify
from . import restart


def registration(identity, expected):
    custody.validate(identity, expected, 16384)
    check(
        identity["cycle"] == 4 and identity["step"] in (4096, 6144, 8834),
        "unexpected checkpoint",
    )
    here = Path(__file__).parent
    return dict(
        identity=identity,
        parameters=200693283,
        precision="cpu-bf16",
        panel=PANEL,
        engine=str(torch.__version__),
        threads=torch.get_num_threads(),
        code=digest(
            [
                custody.implementation(4),
                sha(scoring.__file__),
                sha(restart.__file__),
                sha(__file__),
                sha(here / "__init__.py"),
            ]
        ),
    )


def recover(folder, info, subset, compute, receipt):
    if compute is not None:
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not (folder / "bind.json").exists():
            check(
                not folder.is_symlink()
                and not any(folder.iterdir())
                and receipt is None,
                "unexpected directory",
            )
            custody.emit(folder / "bind.json", info)
    prior, chain = restart.read_prefix(folder, receipt)
    check(prior[0] == info and len(subset) == 16, "changed model, code or targets")
    rows = []
    for i, (meta, seq) in enumerate(subset, 1):
        key = digest([info, meta, i])
        if i < len(prior):
            values = prior[i]
        else:
            check(compute is not None, "missing document")
            a, b = compute(seq)
            values = dict(identity=key, nll=a, head_off_nll=b)
        check(
            set(values) == {"identity", "nll", "head_off_nll"}
            and values["identity"] == key
            and all(
                type(values[k]) is float and 0 < values[k] < math.inf
                for k in ("nll", "head_off_nll")
            ),
            "wrong paired result",
        )
        if i >= len(prior):
            path = folder / restart.NAMES[i]
            custody.emit(path, values)
            check(custody.consume(chain, path) == values, "write verification failed")
            print(i, "saved receipt=" + chain.hexdigest(), file=sys.stderr, flush=True)
        rows.append((meta, values))
    return rows, chain.hexdigest()


def summary(info, rows):
    def score(key):
        return report([(m, row[key]) for m, row in rows])

    return dict(
        identity=info["identity"],
        text_parameters=info["parameters"],
        copy_off=score("head_off_nll"),
        **score("nll"),
        split="development",
        precision=info["precision"],
        torch=info["engine"],
    )


@torch.inference_mode()
def run(pilot, primary, base, private, expected, receipt=None, checkpoint=None):
    subset = verify(texts(pilot, primary, base))
    if checkpoint is not None:
        model, identity = load(checkpoint, expected, 16384)
        check(
            model.cfg.decoder == "ar"
            and sum(p.numel() for p in model.parameters()) == 200693283,
            "different reader",
        )

        def compute(seq):
            value = scoring.score_suffix(
                model, torch.tensor([seq], dtype=torch.long), head_off=True
            )[0]
            return value["nll"], value["head_off_nll"]

    else:
        check(receipt is not None, "retained receipt required")
        prior, _ = restart.read_prefix(private, receipt)
        identity = prior[0]["identity"]
        compute = None
    info = registration(identity, expected)
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        rows, pin = recover(private, info, subset, compute, receipt)
    check(checkpoint is not None or receipt == pin, "partial replay")
    return summary(info, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pilot", "primary", "base", "private"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--expected", required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--receipt")
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(**vars(parser.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
