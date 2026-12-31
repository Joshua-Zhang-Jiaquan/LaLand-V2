"""Read only the registered cycle-four development outputs and training sidecars."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from confirmation import stages
from cycle_four import campaign, layout
from cycle_four_audit.gates import _file, _original, TOKENS
from data import read, sha
from evaluation.long_context import is_hash, digest as commitment
from training import config

from . import ARMS, analyze, digest, require

TICKET = "8c8a47ad74b4774793579db94277efc160a8f7e95d2afef6a548078b6602a522"


def take(root, arm, step, ticket, expected):
    recipe = campaign.Recipe(**campaign.design(arm, 120))
    require(
        ticket["recipes"][recipe.id] == commitment(recipe.__dict__)
        and ticket["attempts"][recipe.id] == "001",
        "changed registration",
    )
    out = root / "results" / recipe.id
    stage, cap, batch = config.STEPS[step - 1]
    require(
        stage > 0 and step in campaign.STOPS and is_hash(expected),
        "unregistered long step",
    )
    start = config.STARTS[stage]
    hourly = 0.0
    profile_rows = []
    with _file(out, "training.jsonl").open() as f:
        for i in range(1, step + 1):
            line = f.readline()
            require(line.endswith("\n"), "partial training row")
            row = json.loads(line)
            require(
                row["step"] == i
                and row["tokens"] == TOKENS[i]
                and (row["stage"], row["width"], row["batch"]) == config.STEPS[i - 1]
                and math.isfinite(row["hours"])
                and row["hours"] >= hourly,
                "changed training cursor",
            )
            hourly = row["hours"]
            if start <= i < start + 120:
                profile_rows.append(row)
    m = read(_file(out, f"step-{step:06d}.json"))
    r = read(_file(out, f"dev-{step}.json"))
    replay = read(_file(out, f"replay-{cap}.json"))
    profile = read(_file(out, f"profile-{cap}.json"))
    require(
        m["sha256"] == expected
        and m["step"] == step
        and step in m["pins"]
        and m["seed"] == 42
        and m["tokens"] == row["tokens"]
        and m["world"] == 8
        and m["long_dev"] == config.LONG_DEV
        and m["inventory"] == config.INVENTORY
        and m["recipe"] == recipe.fixed()
        and m["source"] == ticket["source"]
        and m["release_sha256"] == ticket["release"]
        and m["replays"][str(stage)] == replay
        and row["dev_metric"] == "causal"
        and row["dev"] == r["causal"]
        and hourly == r["hours"] == m["hours"]
        and hourly > 0,
        "sidecars or receipts differ",
    )
    ver = stages._profile(
        dict(
            profile=profile,
            measurements=profile_rows,
            replay=replay,
            execution_sha256=sha(_file(out, f"execution-{cap}.json")),
        ),
        stage,
    )
    _original(r, cap, {})
    require(
        r["split"] == "development" and r["decoder"] == "ar", "development records only"
    )
    anchor = read(_file(out, "canonical-8834.json"))
    require(
        commitment(anchor) == read(_file(out, "dev-8834.json"))["canonical_sha256"],
        "original anchor changed",
    )
    _original(anchor, 16384, {})
    stages.development._paired(r, anchor)
    return (
        dict(
            checkpoint=expected,
            evidence=commitment([row, m, r, profile]),
            corpus=commitment(m["data"]),
            profile=ver,
            peak_board_gib=profile["peak_board_gib"],
            blocked=m.get("blocked"),
            reported_gate=r.get("promotion"),
        ),
        r,
    )


def evaluate(root, step, expected):
    require(
        step in campaign.STOPS[2:] and len(expected) == 4 and len(set(expected)) == 4,
        "expected a registered long stage and four unique pins",
    )
    ticket = read(_file(root / "locks" / campaign.VERSION, TICKET + ".json"))
    require(
        commitment(ticket) == TICKET
        and ticket["panel"] == layout.PANEL
        and ticket["version"] == campaign.VERSION,
        "wrong round",
    )
    cap = config.STEPS[step - 1][1]
    info, reports = {}, {}
    for arm, pin in zip(ARMS, expected, strict=True):
        info[arm], reports[arm] = take(root, arm, step, ticket, pin)
    require(
        len({meta["corpus"] for meta in info.values()}) == 1, "different data receipts"
    )
    loc = Path(__file__).parent
    implementation = digest(
        [sha(loc / p) for p in ("DESIGN.md", "__init__.py", "__main__.py")]
    )
    return dict(
        version="cycle-four-window-gain-v1",
        split="development",
        step=step,
        cap=cap,
        positions=TOKENS[step],
        ticket=TICKET,
        seed=42,
        implementation=implementation,
        numpy=str(np.__version__),
        readers=info,
        results=analyze(reports, cap),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--expected", nargs=4, required=True)
    print(
        json.dumps(
            evaluate(**vars(parser.parse_args())),
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
    )
