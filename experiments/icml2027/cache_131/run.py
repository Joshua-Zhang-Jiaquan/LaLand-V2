"""Offline sparse history experiment. Reads committed training inputs only."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import cache_131_stats as stats
from donor_65.members import sha, require
from source_131 import run as packet
import source_131_verify as verify
from suffix_cache import index
from window_gain import digest
from . import engine as c

HERE = Path(__file__).resolve().parent
PLAN = "696c7bc494b579694d006fab5a72840e1143f06c11ec2d77cdb1ba738a660ea1"
INITIAL = (
    "b7fe18366a7e27810f0d31ddc5c42b0f506c5ab33d36c6f89995ab9f74c1b00a",
    "0371f1946512d41394ba48475203fd545d536b980057a6064d5bfbe7231e1cff",
)


def endpoint(root, pilot, step, archive, pin, receipt):
    require(
        type(step) is int
        and step in packet.STEPS
        and step < packet.FIRST
        and (step != 10882 or (pin, receipt) == INITIAL),
        "incorrect checkpoint or input",
    )
    evidence = packet.HERE / "evidence"
    published, channels = verify._read(
        archive, evidence / f"step-{step}.json", pin, receipt
    )
    header, docs, labels, repeats = packet.attach(
        root, pilot, step, evidence / f"f2-{step}.json", published["binding"]["profile"]
    )
    require(
        digest(header) == digest(published["binding"])
        and labels == ["en"] * 6 + ["math"] * 66,
        "wrong source identity",
    )
    stored, chain = packet.snapshot(archive, receipt, True)
    decoded = [packet.decode(j, x) for j, x in enumerate(stored[1:])]
    v, f, o = zip(*decoded, strict=True)
    raw, flags = np.concatenate(v), np.concatenate(f)
    require(
        chain.hexdigest() == receipt
        and digest(stored[0]) == digest(header)
        and digest(o) == published["ordered"]
        and digest(packet.analysis.report(raw, flags, labels, repeats))
        == digest(published["results"]),
        "neural archive not reproducible",
    )
    bases = np.stack(
        [channels[t].reshape(36, 2, 256) for t in ("live_short", "live_full")], axis=2
    ).astype(np.float64)
    require(
        np.array_equal(bases, raw[:, [0, 4]].reshape(bases.shape)),
        "wrong neural channel",
    )
    witness = dict(
        step=step,
        receipt=receipt,
        source=pin,
        profile=header["profile"],
        checkpoint=header["checkpoint"],
        input_roster=header["inputs"],
        gate_chains=header["gate_chains"]["F2"],
    )
    return witness, docs, bases, published["results"]["effects"]["all"]["live_length"]


def decisions(table):
    rows = table["scores"]["neural65"]

    def passed(*args):
        return all(rows[k]["ci95"][0] > 0 for k in args)

    useful = passed("posterior_length", "posterior_gain", "posterior_swap")
    return dict(
        lexical=useful, adaptive=useful and passed("over_fixed", "over_static", "extra")
    )


def run(root, pilot, archive, source, receipt):
    require(
        sha(HERE / "DESIGN.md") == PLAN
        and torch.get_num_threads() == 1
        and len(archive) == len(source) == len(receipt) in (1, 2),
        "changed plan or incomplete arguments",
    )
    steps = packet.STEPS[: len(archive)]
    tasks = [
        endpoint(root, pilot, *row)
        for row in zip(steps, archive, source, receipt, strict=True)
    ]
    links, text, bases, checks = zip(*tasks, strict=True)
    if len(tasks) == 2:
        require(
            text[0] == text[1]
            and links[0]["input_roster"] == links[1]["input_roster"]
            and links[0]["gate_chains"] == links[1]["gate_chains"][:-1]
            and links[0]["checkpoint"] != links[1]["checkpoint"]
            and links[0]["receipt"] != links[1]["receipt"],
            "unmatched measurements",
        )
    ids = np.stack([np.frombuffer(d, dtype="<u4") for d in text[0]]).reshape(
        36, 2, c.LENGTH
    )
    values, old, info = c.analyze(ids, np.stack(bases))
    paired = [(b, v, old) for b, v in zip(bases, values, strict=True)]
    results = []
    for i, (item, ref) in enumerate(zip(paired, checks, strict=True)):
        table = stats.summarize(*item, previous=paired[0] if i else None)
        cell = table["scores"]["scope"]["base"]
        require(
            all(
                np.allclose(cell[k], ref[k], atol=1e-12, rtol=0)
                for k in ("mean", "ci95")
            )
            and all(
                abs(cell["by_domain"][k] - ref["by_domain"][k]) < 1e-12
                for k in ("math", "en")
            ),
            "unreconciled neural scope effects",
        )
        results.append(
            dict(
                step=steps[i],
                primary=steps[i] == 11394,
                comparisons=table,
                criteria=decisions(table),
            )
        )
    sources = [
        __file__,
        stats.__file__,
        c.__file__,
        c.oracle.__file__,
        c.e.__file__,
        index.__file__,
        c.bind.__code__.co_filename,
        verify.__file__,
        verify.endpoint.__code__.co_filename,
    ]
    return dict(
        version="cache-131-v1",
        design=PLAN,
        code=digest([sha(Path(p)) for p in sources]),
        split="training",
        primary=11394,
        arm="F2",
        seed=42,
        minimum_distance=65537,
        inputs=links,
        audit=info,
        results=results,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    cli = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("root", "pilot"):
        cli.add_argument("--" + name, type=Path, required=True)
    for name in ("archive", "source", "receipt"):
        cli.add_argument(
            "--" + name,
            type=Path if name == "archive" else str,
            nargs="+",
            required=True,
        )
    print(
        json.dumps(
            run(**vars(cli.parse_args())), indent=2, sort_keys=True, allow_nan=False
        )
    )
