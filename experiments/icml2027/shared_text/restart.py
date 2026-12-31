"""One process per CPU reference, with independent per-document receipts."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from importlib.metadata import version

import torch
from data import check, sha
from distant_sums.custody import emit, consume
from iterative.comparison import MODEL
from qwen4b import BASE, PRIMARY
from evaluation.long_context import digest
from . import PANEL, texts, report
from .score import reference, score_one

NAMES = ["bind.json"] + [f"row-{i:02d}.json" for i in range(16)]


def read_prefix(folder, receipt):
    check(folder.is_dir() and not folder.is_symlink(), "wrong private directory")
    found = {p.name for p in folder.glob("*.json")}
    check(
        found == set(NAMES[: len(found)]) and 0 < len(found) <= len(NAMES),
        "incomplete prefix",
    )
    chain = hashlib.sha256()
    entries = [consume(chain, folder / name) for name in NAMES[: len(found)]]
    check(
        (len(found) == 1 and receipt is None) or chain.hexdigest() == receipt,
        "unverified receipt",
    )
    return entries, chain


def registration(info):
    src = Path(__file__).parent
    from qwen4b import diagnostic
    from reference_probe import runtime
    from transformers.models.qwen3_5 import modeling_qwen3_5

    files = [
        src / name for name in ("__init__.py", "score.py", "bounded.py", "restart.py")
    ]
    files.extend(Path(mod.__file__) for mod in (diagnostic, runtime, modeling_qwen3_5))
    return dict(
        info=info,
        panel=PANEL,
        precision="cpu-bf16",
        threads=torch.get_num_threads(),
        version=version("transformers"),
        torch=str(torch.__version__),
        backend="sdpa-per-kv-head",
        loader=digest([sha(p) for p in files]),
    )


def collect(folder, info, subset, compute, receipt):
    if compute is not None:
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not (folder / NAMES[0]).exists():
            check(
                not folder.is_symlink()
                and not any(folder.iterdir())
                and receipt is None,
                "unexpected files",
            )
            emit(folder / NAMES[0], info)
    prior, chain = read_prefix(folder, receipt)
    check(prior[0] == info and len(subset) == 16, "changed code, reference or sample")
    rows = []
    for i, (meta, seq) in enumerate(subset, 1):
        identity = digest([info, meta, i])
        if i < len(prior):
            row = prior[i]
        else:
            check(compute is not None, "missing result")
            row = dict(identity=identity, nll=compute(seq))
        check(
            set(row) == {"identity", "nll"}
            and row["identity"] == identity
            and type(row["nll"]) is float
            and 0 < row["nll"] < math.inf,
            "bad result",
        )
        if i >= len(prior):
            path = folder / NAMES[i]
            emit(path, row)
            check(consume(chain, path) == row, "failed readback")
            print(i, "saved receipt=" + chain.hexdigest(), file=sys.stderr, flush=True)
        rows.append((meta, row["nll"]))
    return rows, chain.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("pilot", "primary", "base", "private"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--model", choices=(PRIMARY, BASE, MODEL), required=True)
    p.add_argument("--receipt")
    p.add_argument("--replay", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    folder = a.primary if a.model == PRIMARY else a.base
    subset = texts(a.pilot, a.primary, a.base)
    if a.replay:
        check(a.receipt is not None, "replay requires a trusted receipt")
        prior, _ = read_prefix(a.private, a.receipt)
        info = prior[0]["info"]
        check(info["model"] == a.model, "wrong reference")
        compute = None
    else:
        net, head, info = reference(folder, a.model)
        print("verified reference", file=sys.stderr, flush=True)

        def compute(seq):
            return score_one(net, head, seq)

    lock = registration(info)
    rows, pin = collect(a.private, lock, subset, compute, a.receipt)
    out = dict(registration=lock, receipt=pin, split="development", **report(rows))
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
