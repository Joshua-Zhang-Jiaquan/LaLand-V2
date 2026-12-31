"""Score current and exchanged training histories with a single bounded posterior."""

from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
import torch

from cache_131 import engine as c
from donor_65.members import sha
import guard_replay
import guard_stats
import history_guard
from history_guard.bounds import bounds
from strict_compare import run as prior
from window_gain import digest
from . import require, score

HERE = Path(__file__).resolve().parent
DESIGN = "69cd1c53b65a5fbc1637654e0535b8c781eb3449ee24b58d89d9877f463ab557"
FIRST = "659a2a076f2fb2b983dfec0836408149a399f9c5bc7edc45a15f50210b6c78bd"
STEPS = (10882, 11394)


def recover(parent, **args):
    """Capture only authenticated arrays in process. Rebuild every earlier comparison."""
    n = len(args["archive"])
    require(n in (1, 2) and (n == 2 or parent == FIRST))
    path = prior.HERE / "evidence" / f"step-{STEPS[n-1]}.json"
    require(path.resolve() == path and sha(path) == parent)
    old = []
    history = []
    extra = []

    def verified(expected, **kw):
        original, arrays = prior.reproduce(expected, **kw)
        old.append(arrays[2:])
        return original, arrays

    def capture_stream(seq, bases):
        rows, labels = prior.dual.stream(seq, bases)
        history.append(score(seq, bases, rows, c.EXCHANGE))
        return rows, labels

    def compare(*inputs):
        new, counts = prior.calculate(*inputs)
        # Authenticate this additional scan against the original position digest
        # and the two-length online scores saved by the unmodified replay.
        dynamic, _ = c.bind(prior.dual.calculate, stream=capture_stream)(*inputs)
        require(len(old) == 1 and np.array_equal(dynamic, old[0][1]))
        extra.append(new[:2])
        return new, counts

    replay = c.bind(prior.run, reproduce=verified, calculate=compare)(**args)
    require(len(old) == len(extra) == 1 and len(history) == 4 * prior.PAIRS)
    require(
        sha(path) == parent and digest(replay) == digest(json.loads(path.read_bytes()))
    )
    require([r["step"] for r in replay["results"]] == list(STEPS[:n]))
    require(
        replay["arm"] == "F2"
        and replay["seed"] == 42
        and replay["primary"] == 11394
        and replay["eligible_for_selection"] is False
        and replay["split"] == "training diagnostic"
    )
    guarded = (
        np.stack(history, axis=1)
        .reshape(n, prior.PAIRS, 2, 2, 2, c.TARGETS)
        .swapaxes(3, 4)
    )
    values, original = old[0]
    child, strict = extra[0]
    require(original.shape == child.shape == strict.shape == guarded.shape)
    return replay, (values, original, child, strict, guarded)


def decision(t):
    main = t["scores"]["neural65"]
    core = all(main[k]["ci95"][0] > 0 for k in ("over_buffer", "swap", "reduced_harm"))
    split = all(
        main[k]["ci95"][0] > 0 for k in ("over_full_budget", "over_strict_budget")
    )
    return dict(joint=core, split_advantage=core and split)


def verify_risk(actual, reference):
    for key in (
        "recipients",
        "regressions",
        "max_positive_increase",
        "mean_positive_increase",
    ):
        require(abs(actual[key] - reference[key]) <= 1e-12)


def run(*, parent, **args):
    require(sha(HERE / "DESIGN.md") == DESIGN and torch.get_num_threads() == 1)
    replay, arrays = recover(parent, **args)
    out = []
    previous = None
    lower = bounds()
    for row, current in zip(replay["results"], zip(*arrays, strict=True), strict=True):
        stats = guard_stats.summarize(*current, previous=previous)
        for name, limits in lower.items():
            verify_risk(
                stats["strict_risk"][name], row["comparisons"]["recipient_risk"][name]
            )
            verify_risk(
                stats["original_risk"][name], row["comparisons"]["original_risk"][name]
            )
            if row["step"] == 10882:
                risk = stats["recipient_risk"][name]
                require(
                    stats["scores"][name]["over_buffer"]["mean"]
                    >= limits["mean_gain_lower"] - 1e-12
                )
                require(
                    risk["mean_positive_increase"]
                    <= limits["mean_positive_increase_upper"] + 1e-12
                )
        require(row["primary"] is (row["step"] == STEPS[-1]))
        out.append(
            dict(
                step=row["step"],
                primary=row["primary"],
                comparisons=stats,
                decision=decision(stats) if row["primary"] else None,
            )
        )
        previous = current
    sources = (
        __file__,
        guard_replay.__file__,
        guard_stats.__file__,
        history_guard.__file__,
        HERE.parent / "history_guard/bounds.py",
        HERE.parent / "dual_history_stats/__init__.py",
        HERE.parent / "suffix_cache/index.py",
    )
    return dict(
        version="guarded-history-v1",
        torch=str(torch.__version__),
        numpy=str(np.__version__),
        study=DESIGN,
        code=digest([sha(Path(f)) for f in sources]),
        parent=parent,
        original=args["expected"],
        cache=args["cache"],
        seed=42,
        arm="F2",
        split="training diagnostic",
        eligible_for_selection=False,
        primary=11394,
        targets=18432,
        ordered_postings=replay["original_order"],
        excess_bound_nats=history_guard.CAP,
        results=out,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = ArgumentParser(allow_abbrev=False)
    for name in ("root", "pilot"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("archive", "source", "receipt"):
        p.add_argument(
            "--" + name,
            type=Path if name == "archive" else str,
            nargs="+",
            required=True,
        )
    for name in ("cache", "expected", "parent"):
        p.add_argument("--" + name, required=True)
    print(
        json.dumps(
            run(**vars(p.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
