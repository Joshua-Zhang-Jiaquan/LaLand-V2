"""Verify two independent full ledgers, or recheck the published CPU observations."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import math
import re
import sys

HERE = Path(__file__).resolve().parent
IDENTITY = "dbc93ce5815fbda5745f2d6b177000905dd4e06d94e3ee3153a94678794b328d"
RECEIPT = "3ceafab6a6922b6795a46be7b123900d7c82dd5589f10c9160d5a0e037e5f4ad"
GRID = tuple(product(("diffusion", "ar"), ("fp32", "bf16"), (4, 2)))
ARMS = ("serial_nested", "serial_reduced", "paired_nested", "paired_reduced")
METRICS = ("scores", "statistics", "local_gradients", "gradients", "clipped", "weights", "moments")


def canonical(x):
    return (json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def fields(mapping, expected):
    require(type(mapping) is dict and set(mapping) == set(expected), "wrong fields")


def natural(x):
    return type(x) is int and x >= 0


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def reading(m):
    fields(
        m,
        (
            "exact",
            "cosine",
            "relative_l2",
            "max_absolute",
            "different_tensors",
            "different_elements",
            "unused",
            "tensors",
            "elements",
        ),
    )
    require(
        all(
            natural(m[k])
            for k in ("different_elements", "different_tensors", "elements", "tensors", "unused")
        )
        and m["unused"] == 0,
        "missing gradient",
    )
    ct, ce = m["different_tensors"], m["different_elements"]
    require(
        m["elements"] >= m["tensors"] > 0
        and ct <= m["tensors"]
        and ct <= ce <= m["elements"]
        and (ct == 0) == (ce == 0)
        and m["exact"] is (ct == 0),
        "byte mismatch",
    )
    maximum, delta, cosine = m["max_absolute"], m["relative_l2"], m["cosine"]
    require(
        number(maximum)
        and maximum >= 0
        and (delta is None or (number(delta) and delta >= 0))
        and (cosine is None or (number(cosine) and -1 <= cosine <= 1))
        and (ct > 0 or maximum == delta == 0),
        "bad numerical comparison",
    )


def audit_arm(arm, obs, baseline, decoder):
    fields(obs, ("identical", "changed_pairs", "step", "gradient_norm", "work", "comparisons"))
    fields(obs["comparisons"], METRICS)
    for m in obs["comparisons"].values():
        reading(m)
    tensors = obs["comparisons"]
    g = tensors["gradients"]
    for name, multiplier in (("local_gradients", 8), ("clipped", 1)):
        require(
            all(tensors[name][k] == g[k] * multiplier for k in ("tensors", "elements")),
            "reduction extent",
        )
    require(
        tensors["scores"]["elements"] == 3 * 16
        and tensors["statistics"]["elements"] == 5
        and tensors["moments"]["tensors"] == 3 * g["tensors"]
        and tensors["moments"]["elements"] == 2 * g["elements"] + g["tensors"],
        "incomplete optimizer or row measurements",
    )
    changed = obs["changed_pairs"]
    require(natural(changed) and changed <= 128, "invalid route count")
    step = obs["step"]
    fields(
        step,
        ("answers", "answer_count", "denoise", "router", "state_loss", "background", "objective"),
    )
    require(
        all(number(v) for v in step.values())
        and type(step["answer_count"]) is int
        and step["answer_count"] == 32
        and step["state_loss"] == step["router"] == 0
        and math.isclose(
            0.95 * step["denoise"] + 0.05 * step["answers"], step["objective"], rel_tol=1e-14
        )
        and number(obs["gradient_norm"])
        and obs["gradient_norm"] > 0,
        "global loss",
    )
    equal = (
        changed == 0
        and all(m["exact"] for m in tensors.values())
        and canonical(step) == canonical(baseline["step"])
        and canonical(obs["gradient_norm"]) == canonical(baseline["gradient_norm"])
    )
    require(obs["identical"] is equal and (arm != ARMS[0] or equal), "invalid replay verdict")
    fields(obs["work"], ("forward", "backward"))
    calls = 8 if arm.startswith("paired_") else 16
    for w in obs["work"].values():
        fields(w, ("calls", "ce_entries", "ce_positions", "empty_calls", "matmuls", "matrix_flops"))
        require(
            all(natural(v) for v in w.values())
            and w["calls"] == calls
            and 0 < w["ce_positions"] <= 13 * (w["ce_entries"] - w["empty_calls"])
            and 0 < w["matmuls"] < w["matrix_flops"],
            "invalid counters",
        )
    forward = obs["work"]["forward"]
    require(
        forward["ce_positions"] == baseline["work"]["forward"]["ce_positions"]
        and forward["ce_positions"] == (3104 if decoder == "ar" else 1942),
        "wrong active positions",
    )


def verify(record):
    fields(record, ("source", "results"))
    source = record["source"]
    require(
        sha256(canonical(source)).hexdigest() == IDENTITY
        and source["hardware_eligible"] is False
        and sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() == source["design"],
        "identity",
    )
    results = record["results"]
    require(type(results) is list and len(results) == len(GRID), "incomplete grid")
    initial = {}
    for r, config in zip(results, GRID, strict=True):
        fields(
            r,
            (
                "cells",
                "decoder",
                "precision",
                "group",
                "initial",
                "inputs_sha256",
                "reference_pages",
            ),
        )
        require(
            (r["decoder"], r["precision"], r["group"]) == config and type(r["group"]) is int,
            "configuration order",
        )
        keys = tuple(r[k] for k in ("initial", "inputs_sha256", "reference_pages"))
        require(
            all(re.fullmatch("[0-9a-f]{64}", k) for k in keys)
            and initial.setdefault(r["decoder"], keys) == keys,
            "initialization or input mismatch",
        )
        fields(r["cells"], ARMS)
        ref = r["cells"][ARMS[0]]
        for arm in ARMS:
            audit_arm(arm, r["cells"][arm], ref, r["decoder"])
    return record


def read(directory):
    require(
        directory.is_dir()
        and not directory.is_symlink()
        and {f.name for f in directory.iterdir()} == {f"{i}.json" for i in range(8)},
        "receipt inventory",
    )
    records = []
    for i in range(8):
        path = directory / f"{i}.json"
        require(
            path.is_file() and not path.is_symlink() and 0 < path.stat().st_size < 50000,
            "receipt file",
        )
        raw = path.read_bytes()
        row = json.loads(raw)
        fields(row, ("source", "setting", "result"))
        require(
            canonical(row) == raw
            and type(row["setting"]) is int
            and row["setting"] == i
            and (not records or records[0]["source"] == row["source"]),
            "receipt bytes",
        )
        records.append(row)
    return verify(dict(source=records[0]["source"], results=[x["result"] for x in records]))


def paired(left, right):
    a = read(left)
    b = read(right)
    require(
        not left.samefile(right)
        and all(not (left / f"{i}.json").samefile(right / f"{i}.json") for i in range(8)),
        "use separate outputs",
    )
    require(canonical(a) == canonical(b), "different runs")
    return a


def load():
    data = (HERE / "evidence.json").read_bytes()
    require(sha256(data).hexdigest() == RECEIPT, "receipt pin")
    record = verify(json.loads(data))
    require(canonical(record) == data, "receipt format")
    return record


def table(record):
    for r in record["results"]:
        cells = r["cells"]

        def total(name, key):
            return sum(w[key] for w in cells[name]["work"].values())

        base = total(ARMS[0], "matrix_flops")
        for arm in ARMS:
            a = cells[arm]
            print(
                r["decoder"],
                r["precision"],
                r["group"],
                arm,
                a["identical"],
                a["changed_pairs"],
                1 - total(arm, "matrix_flops") / base,
                total(arm, "matmuls"),
                total(arm, "ce_positions"),
                a["comparisons"]["gradients"]["relative_l2"],
                a["comparisons"]["weights"]["max_absolute"],
            )


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("--pair", type=Path, nargs=2)
    args = parser.parse_args()
    if args.pair:
        sys.stdout.buffer.write(canonical(paired(*args.pair)))
    else:
        table(load())
