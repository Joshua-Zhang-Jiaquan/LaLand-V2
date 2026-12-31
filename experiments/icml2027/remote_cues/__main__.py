"""Replay the registered cycle-four language panel with an address intervention."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from context_value.__main__ import take
from cycle_four import layout, campaign
from cycle_four_audit.gates import _file, TOKENS
from data import check, read, sha
from distant_sums import custody
from distant_sums.reader import load
from evaluation.long_context import digest, is_hash

from . import summary
from .intervention import score

STEPS = (2048, 4096, 6144, 8834)
ARMS = ("F2", "F1")
REGISTRATION = "8c8a47ad74b4774793579db94277efc160a8f7e95d2afef6a548078b6602a522"
TOTAL = len(summary.DOMAINS) * summary.N
FILES = ["bind.json"] + [f"doc-{i:03d}.json" for i in range(TOTAL)]


def snapshot(folder, receipt, replay):
    check(folder.is_dir() and not folder.is_symlink(), "private results location")
    files = {p.name for p in folder.glob("*.json")}
    check(
        1 <= len(files) <= len(FILES) and files == set(FILES[: len(files)]),
        "gapped private results",
    )
    check(not replay or len(files) == len(FILES), "incomplete evaluation")
    chain = hashlib.sha256()
    records = [custody.consume(chain, folder / n) for n in FILES[: len(files)]]
    check(
        (not replay and len(files) == 1 and receipt is None)
        or chain.hexdigest() == receipt,
        "receipt required for every scored prefix",
    )
    return records, chain


def verified(root, pilot, step, arm, expected):
    check(
        arm in ARMS and type(step) is int and step in STEPS and is_hash(expected),
        "unregistered measurement",
    )
    ticket = read(_file(root / "locks" / "iterative-v4", REGISTRATION + ".json"))
    check(
        digest(ticket) == REGISTRATION
        and ticket["version"] == campaign.VERSION
        and ticket["panel"] == layout.PANEL
        and ticket["cases"] == layout.commitment(pilot, True),
        "registration mismatch",
    )
    info, reference = take(root, step, arm, ticket, ticket["suffixes"])
    check(
        not info["blocked"] and info["checkpoint"] == expected,
        "blocked or different checkpoint",
    )
    out = root / "results" / campaign.Recipe(**campaign.design(arm, 120)).id
    report = read(_file(out, f"dev-{step}.json"))
    check(
        layout.cases(report) == ticket["cases"]
        and reference
        == [[r["short"]["nll"], r["long"]["nll"]] for r in report["rows"]],
        "development scores changed",
    )
    docs = layout._documents(pilot)
    indices, _ = layout._select(docs, layout._lengths(pilot))
    sources = []
    check(len(report["rows"]) == TOTAL, "incomplete source inventory")
    for ordinal, row in enumerate(report["rows"]):
        d, i = divmod(ordinal, summary.N)
        x = docs[d, indices[d][i]]
        check(
            (row["domain"], row["id"]) == (summary.DOMAINS[d], i)
            and len(x) == layout.WIDTH == 16384
            and row["source"] == layout.dev._digest(x)
            and row["suffix"] == layout.dev._digest(x[-256:])
            and row["tokens"] == 256,
            "different source or target",
        )
        sources.append(x)
    identity = dict(
        arm=arm,
        step=step,
        cycle=4,
        seed=42,
        positions=TOKENS[step],
        source=ticket["source"],
        release=ticket["release"],
        checkpoint=expected,
    )
    custody.validate(identity, expected, layout.WIDTH)
    here = Path(__file__).parent
    binding = dict(
        version="cycled-address-intervention-v1",
        registration=REGISTRATION,
        panel=ticket["cases"],
        evidence=info["evidence"],
        identity=identity,
        precision="cpu-bf16",
        torch=str(torch.__version__),
        code=digest(
            [
                custody.implementation(4),
                sha(here / "DESIGN.md"),
                *[sha(f) for f in sorted(here.glob("*.py"))],
                sha(Path(take.__code__.co_filename)),
                sha(layout.__file__),
            ]
        ),
    )
    return out / f"step-{step:06d}.pt", binding, sources, reference


def reconcile(rows, reference):
    """Expose CPU and native training-side discrepancies without filtering documents."""
    from_cpu = np.array([r["mean"] for r in rows]).mean(1)[:, :2, 0]
    training = np.asarray(reference, dtype=np.float64)
    check(
        from_cpu.shape == training.shape == (TOTAL, 2)
        and np.isfinite(training).all()
        and (training >= 0).all(),
        "invalid native reference",
    )
    delta = from_cpu - training
    return {
        name: dict(
            cpu=float(from_cpu[:, i].mean()),
            training=float(training[:, i].mean()),
            mean_difference=float(delta[:, i].mean()),
            mean_absolute=float(abs(delta[:, i]).mean()),
            max_absolute=float(abs(delta[:, i]).max()),
        )
        for i, name in enumerate(("short", "full"))
    }


@torch.inference_mode()
def evaluate(root, pilot, step, arm, expected, private, receipt, replay):
    checkpoint, info, sources, reference = verified(root, pilot, step, arm, expected)
    if not replay:
        private.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not (private / FILES[0]).exists():
            check(
                not private.is_symlink()
                and not any(private.iterdir())
                and receipt is None,
                "unexpected private contents",
            )
            custody.emit(private / FILES[0], info)
    previous, chain = snapshot(private, receipt, replay)
    check(info == previous[0], "wrong implementation, checkpoint or panel")
    if not replay:
        m, meta = load(checkpoint, expected, layout.WIDTH)
        check(meta == info["identity"], "checkpoint identity changed")
    rows = []
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for k, doc in enumerate(sources):
            if k + 1 < len(previous):
                record = previous[k + 1]
            else:
                check(not replay, "incomplete response")
                row = summary.packed(*score(m, layout.dev._tensor(m, doc[None, :])))
                summary.checked(row)
                record = dict(ordinal=k, data=row)
                path = private / FILES[k + 1]
                custody.emit(path, record)
                check(custody.consume(chain, path) == record, "wrong readback")
                print(
                    k + 1,
                    "documents complete receipt=" + chain.hexdigest(),
                    file=sys.stderr,
                    flush=True,
                )
            check(
                type(record["ordinal"]) is int
                and record["ordinal"] == k
                and set(record) == {"ordinal", "data"},
                "different order",
            )
            summary.checked(record["data"])
            rows.append(record["data"])
    return dict(
        binding=info,
        split="development",
        documents=TOTAL,
        targets=TOTAL * 256,
        draws=summary.DRAWS,
        receipt=chain.hexdigest(),
        groups=summary.describe(rows),
        native_check=reconcile(rows, reference),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--expected", required=True)
    parser.add_argument("--step", type=int, choices=STEPS, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--receipt")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(evaluate(**vars(args)), sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
