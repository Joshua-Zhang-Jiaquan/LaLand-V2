"""Replay dual-history decisions on authenticated F2 training inputs only."""

from argparse import ArgumentParser
from hashlib import sha256
from math import log
from pathlib import Path
import json
import sys
from types import SimpleNamespace

import numpy as np
import torch

from cache_131 import engine as c, run as previous
from donor_65.members import require, sha
from suffix_cache.index import Index
from window_gain import digest
import dual_history_stats as stats

from . import State, crop

HERE = Path(__file__).resolve().parent
DESIGN = "6924a155745f6762842db6a435889e928655dc7a2001bbbe68707b850380db61"
FIRST = "aa89a9ac1e452ac072135a741cd8725804d246d2eadc48162390fd4c9073416f"
NEURAL = ("neural65", "neural131")


def reproduce(root, pilot, archive, source, receipt, cache):
    """Capture validated arrays on the original study's call stack, locally."""
    n = len(archive)
    require(n in (1, 2) and (n != 1 or cache == FIRST), "unexpected measurement")
    step = (10882, 11394)[n - 1]
    path = previous.HERE / "evidence" / f"step-{step}.json"
    require(
        path.resolve() == path and sha(path) == cache, "cache study digest mismatch"
    )
    capture = []

    def checked(ids, bases):
        out = c.analyze(ids, bases)
        capture.append((ids, bases, out[0]))
        return out

    adapter = SimpleNamespace(**vars(c))
    adapter.analyze = checked
    replay = c.bind(previous.run, c=adapter)
    report = replay(root, pilot, archive, source, receipt)
    require(
        len(capture) == 1
        and sha(path) == cache
        and digest(report) == digest(json.loads(path.read_bytes())),
        "cache replay failed",
    )
    return report, capture[0]


def stream(x, bases):
    """One lookup per observed label shared among all scores for this history."""
    require(
        x.shape == (c.LENGTH,)
        and bases.shape in ((1, 2, 256), (2, 2, 256))
        and bases.dtype == np.float64
        and np.isfinite(bases).all()
        and bases.min() >= 0,
        "unverified inputs",
    )
    table = Index(c.LENGTH)
    for token in x[: -c.TARGETS].tolist():
        table.append(token)
    channels = bases.reshape(-1, c.TARGETS)
    out = np.empty((len(channels), 2, c.TARGETS))
    states = [State() for _ in channels]
    rows = []
    for j in range(c.TARGETS):
        require(table.position == c.LENGTH - c.TARGETS + j, "prefix cursor")
        row = table.lookup()
        rows.append(row)
        rules = [s.predict(row, c.EXCHANGE) for s in states]
        token = int(x[table.position])
        for i, rule in enumerate(rules):
            states[i], out[i, 0, j], out[i, 1, j] = rule.observe(token, channels[i, j])
        table.append(token)
    return rows, out.reshape(len(bases), 2, 2, c.TARGETS)


def calculate(ids, bases, order):
    """Replay both full and exchanged streams and check every cropped posting."""
    results = np.empty((*bases.shape[:-1], 2, 2, c.TARGETS))
    witness = sha256()
    for i, pair in enumerate(ids):
        for j, seq in enumerate(pair):
            _, _, _, swap = c.histories(seq, pair[1 - j])
            full, scores = stream(seq, bases[:, i, j])
            swapped, other = stream(swap, bases[:, i, j])
            results[:, i, j, :, 0] = scores
            results[:, i, j, :, 1] = other
            nominal = [crop(row, c.LENGTH - c.SHORT) for row in full]
            buffered = [crop(row, c.EXCHANGE) for row in full]
            require(
                buffered == [crop(row, c.EXCHANGE) for row in swapped],
                "recipient changed",
            )
            trace = [nominal, buffered, full, swapped]
            witness.update(
                sha256(json.dumps(trace, separators=(",", ":")).encode()).digest()
            )
        if (i + 1) % 6 == 0:
            print(i + 1, "paired histories checked", file=sys.stderr, flush=True)
    require(witness.hexdigest() == order, "disagreement with independent cache scans")
    return results[..., 0, :], results[..., 1, :]


def criteria(table):
    return all(
        table["scores"]["neural65"][k]["ci95"][0] > 0
        for k in ("over_buffer", "over_full", "over_static", "swap")
    )


def reconcile(report, table):
    for name in NEURAL:
        old = report["comparisons"]["scores"][name]
        for k, v in (
            ("full_length", "posterior_length"),
            ("full_swap", "posterior_swap"),
            ("full_over_base", "posterior_gain"),
        ):
            earlier = old[v]
            current = table["scores"][name][k]
            for field in ("mean", "ci95"):
                require(
                    np.allclose(earlier[field], current[field], atol=1e-12, rtol=0),
                    "mismatched comparison",
                )


def run(**kwargs):
    require(
        sha(HERE / "DESIGN.md") == DESIGN and torch.get_num_threads() == 1,
        "changed design",
    )
    report, (ids, bases, values) = reproduce(**kwargs)
    order = report["audit"]["order"]
    dynamic, static = calculate(ids, bases, order)
    current = []
    prev = None
    for row, b, v, d, s in zip(
        report["results"], bases, values, dynamic, static, strict=True
    ):
        scores = stats.summarize(b, v, d, s, previous=prev)
        reconcile(row, scores)
        current.append(
            dict(
                step=row["step"],
                primary=row["primary"],
                comparisons=scores,
                conjunction=criteria(scores),
            )
        )
        prev = (b, v, d, s)
    files = [HERE / "__init__.py", Path(__file__), Path(stats.__file__)]
    return dict(
        version="dual-history-v1",
        design=DESIGN,
        cache_131=kwargs["cache"],
        cache_code=report["code"],
        code=digest([sha(p) for p in files]),
        numpy=np.__version__,
        inputs=report["inputs"],
        posting_order=order,
        seed=42,
        split="training",
        arm="F2",
        primary=11394,
        min_distance=65537,
        log_loss_cap_per_recipient=log(2) / c.TARGETS,
        targets=18432,
        lookups_per_full_prediction=1,
        results=current,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    cli = ArgumentParser(allow_abbrev=False)
    for name in ("root", "pilot"):
        cli.add_argument("--" + name, type=Path, required=True)
    for name in ("archive", "source", "receipt"):
        cli.add_argument(
            "--" + name,
            type=Path if name == "archive" else str,
            nargs="+",
            required=True,
        )
    cli.add_argument("--cache", required=True)
    print(
        json.dumps(
            run(**vars(cli.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
