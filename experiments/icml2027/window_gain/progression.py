"""Read paired capped development scores at ordinary mid-stage 65K checkpoints."""

import argparse
import itertools
import json
import math
from pathlib import Path
import numpy as np

from donor_65.members import read, sha
from . import ARMS, PAIRS, STRATA, DRAWS, cases, digest, fractions, require, summary

ROOT = Path(__file__).parent
START = 8954
BASE = "265930be031514f44965585f6d3216d227d5397de3d0b21a4828a59b27101d98"


def file(p):
    require(p.is_file() and not p.is_symlink(), "wrong development file")
    return json.loads(p.read_bytes())


def text(report, anchor):
    require(
        all(
            report[k] == anchor[k]
            for k in (
                "protocol",
                "panel",
                "tokenizer",
                "decoder",
                "region_metric",
                "split",
                "span",
                "world",
            )
        )
        and report["split"] == "development"
        and report["span"] == 65536
        and report["world"] == 8
        and not report["constructed"]
        and report["retrieve"] is False
        and not report["trials"]
        and cases(report["rows"], "rows", 65536)
        == cases(anchor["rows"], "rows", 65536),
        "changed ordinary panel or retrieval requested",
    )
    for domain in (*STRATA, None):
        rows = [r for r in report["rows"] if domain is None or r["domain"] == domain]
        scores = report["metrics"] if domain is None else report["domains"][domain]
        for k in ("short", "long"):
            for field in ("nll", "first", "accuracy", "first_accuracy", "background"):
                x = [r[k][field] for r in rows]
                require(
                    all(math.isfinite(v) and v >= 0 for v in x)
                    and (not field.endswith("accuracy") or max(x) <= 1)
                    and math.isclose(
                        math.fsum(x) / len(x),
                        scores[k][field],
                        rel_tol=1e-12,
                        abs_tol=1e-12,
                    ),
                    "wrong ordinary score",
                )
            mean = scores[k]["nll"]
            bpb = mean * len(rows) * 256 / (math.log(2) * sum(r["bytes"] for r in rows))
            require(
                math.isclose(bpb, scores[k]["bits_per_byte"], rel_tol=1e-12)
                and math.isclose(
                    math.exp(mean), scores[k]["perplexity"], rel_tol=1e-12
                ),
                "bad normalization",
            )
        require(
            abs(
                scores["short"]["nll"]
                - scores["long"]["nll"]
                - scores["short_minus_full_nll"]
            )
            < 1e-12,
            "wrong context gap",
        )
    require(
        report["causal"] == report["metrics"]["long"]["nll"]
        and report["first"] == report["metrics"]["long"]["first"],
        "wrong reported aggregate",
    )


def positions(step):
    return 4757120000 + (step - START) * 1048576


def audit(root, step, key, base):
    folder = root / "results" / ("iterative-v4-" + key.lower() + "-s42")
    a, b = (file(folder / f"step-{n:06d}.json") for n in (START, step))
    before, after = (file(folder / f"dev-{n}.json") for n in (START, step))
    profile = file(folder / "profile-65536.json")
    stream = folder / "training.jsonl"
    require(stream.is_file() and not stream.is_symlink(), "missing updates")
    n = 0
    with stream.open() as f:
        for n, line in enumerate(itertools.islice(f, START - 1, step), START):
            require(line.endswith("\n"), "incomplete observation")
            entry = json.loads(line)
            require(
                entry["step"] == n
                and entry["tokens"] == positions(n)
                and entry["stage"] == 1
                and entry["width"] == 65536
                and entry["batch"] == 16
                and math.isfinite(entry["seconds"])
                and 0 < entry["seconds"],
                "schedule mismatch",
            )
            if n == START:
                require(
                    digest([entry, a, before, profile])
                    == base["readers"][key]["evidence"],
                    "changed profile",
                )
        require(
            n == step
            and entry["dev"] == after["causal"]
            and entry["dev_metric"] == "causal"
            and entry["hours"] == b["hours"] == after["hours"] > a["hours"],
            "unlinked ordinary report",
        )
    require(
        all(
            a[k] == b[k]
            for k in (
                "inventory",
                "long_dev",
                "world",
                "source",
                "release_sha256",
                "recipe",
                "seed",
                "config",
                "replays",
            )
        )
        and a["recipe"]["arm"] == key
        and b["step"] == step
        and b["tokens"] == entry["tokens"]
        and not b.get("blocked")
        and len(b["sha256"]) == 64
        and all(c in "0123456789abcdef" for c in b["sha256"]),
        "changed sidecar",
    )
    text(after, before)
    link = dict(
        checkpoint=b["sha256"],
        evidence=digest([entry, b, after]),
        hours=entry["hours"],
        corpus=digest(b["data"]),
        first=after["first"],
    )
    return link, before["rows"], after["rows"]


def effects(reports):
    w = []
    rng = np.random.default_rng(42)
    for _ in STRATA:
        w.append(fractions(64, rng))
    effects = {}
    for a in ARMS:
        _, old, new = reports[a]
        before, after = (
            np.array(
                [[r["short"]["nll"], r["long"]["nll"]] for r in rows], dtype=np.float64
            )
            for rows in (old, new)
        )
        require(before.shape == after.shape == (256, 2), "wrong comparison")
        effects[a + "_16K"] = after[:, 1]
        effects[a + "_context"] = after[:, 0] - after[:, 1]
        effects[a + "_since_profile"] = before[:, 1] - after[:, 1]
    for l, r in PAIRS:
        effects[l + "_vs_" + r] = effects[r + "_16K"] - effects[l + "_16K"]
        effects[l + "_vs_" + r + "_context"] = (
            effects[l + "_context"] - effects[r + "_context"]
        )
    x = np.stack(list(effects.values()), -1).reshape(4, 64, -1)
    draws = sum(weight @ values for weight, values in zip(w, x, strict=True)) / 4
    return {k: summary(x[:, :, j], draws[:, j], STRATA) for j, k in enumerate(effects)}


def review(root, step):
    require(
        type(step) is int and START < step < 10882 and step % 128 == 0,
        "not a mid-stage checkpoint",
    )
    base = read(ROOT / "evidence/windows-8954.json", BASE)
    records = {a: audit(root, step, a, base) for a in ARMS}
    require(
        len({v[0]["corpus"] for v in records.values()}) == 1
        and len({v[0]["checkpoint"] for v in records.values()}) == 4,
        "wrong training panel",
    )
    return dict(
        reference=BASE,
        implementation=digest(
            [sha(ROOT / p) for p in ("__init__.py", "progression.py")]
        ),
        seed=42,
        draws=DRAWS,
        training_width=65536,
        scoring_width=16384,
        split="development",
        step=step,
        positions=positions(step),
        readers={a: v[0] for a, v in records.items()},
        contrasts=effects(records),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    print(
        json.dumps(
            review(**vars(parser.parse_args())),
            sort_keys=True,
            allow_nan=False,
            indent=2,
        )
    )
