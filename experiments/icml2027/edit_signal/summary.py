"""Bind the three anonymous edit_signal.run outputs. No training or tensor imports."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite, isclose
from pathlib import Path
import re

CONDITIONS = ("plain", "product", "scaled")
POINTS = ("historical", "edited", "exact", "comparison", "condition", "velocity1",
          "velocity2", "correction", "plan", "hidden", "logits", "margin")
PINS = {
    "edit_signal/DESIGN.md": "cda71e4752c219d02c92242fa39ed57fe1e5ff51992c0c3d376ff2d8fda56372",
    "edit_signal/run.py": "71a384e59640888f9b85ab39f35d50c7bb77591265e3afe924e796cfe4772b94",
    "equality_probe/result.json": "2827792843bd9872afb74029e14b6ff00f64bc0f401a0195486b967bc580ee5c",
    "page_comparison/result.json": "6c61571a62b3e8b20400644f4ed1f257e0c38ad351ccc46e217e2ebbd8dacf5d",
    "edit_contrast/DESIGN.md": "d4abbdae38f4d1d10cd62fc316ba8a6c32898747c8800ecc173c9b5fbd7a03db",
    "edit_contrast/run.py": "9d2aa310c0c6e085fef0abd2aa4f99a2284e02ec10368b3a2392f425dcdca2c9",
    "edit_contrast/loss.py": "6983924040a19f0bddd9a610009a040e03b6f97fbe592211747c8b80b10d718e",
}
# Independently retained source SHA-256 and final state of the scaled P2 Product fit.
SCALED = ("7e26f0ee86f07db0af4835354dc21e8dfdf16fb1d6026307cf84189ef981246d",
          "39daf6f96c6fec6c6c9092a87a871ebcb285a7ff47ad212c94529487b5dc2e20")


def need(ok):
    if not ok:
        raise ValueError("inconsistent two-edit evidence")


def keys(x, names):
    need(type(x) is dict and x.keys() == set(names))


def canonical(x):
    return (json.dumps(x, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()


def read(path, pin):
    with Path(path).open("rb") as stream:
        raw = stream.read(1 << 20)
    need(len(raw) < 1 << 20 and sha256(raw).hexdigest() == pin)
    obj = json.loads(raw)
    need(raw == canonical(obj))
    return obj


def parents():
    root = Path(__file__).parent.parent
    items = {}
    for name, pin in PINS.items():
        source = (root/name).read_bytes()
        need(sha256(source).hexdigest() == pin)
        if name.endswith(".json"):
            items[name] = json.loads(source)
    a, b = items["equality_probe/result.json"], items["page_comparison/result.json"]
    need(b["baseline"] == PINS["equality_probe/result.json"]
         and all(a[k] == b[k] for k in ("before", "design", "seed", "updates", "torch"))
         and a["seed"] == 42 and a["updates"] == 192)
    old = b["two_record"]["640"]["scores"]
    need(all(old[k]["intact"]["strict_families"] == 0 for k in ("P2 original", "P2 product")))
    plain = a["training"]["P2"]
    product = b["training"]["P2 product"]
    return a["before"], dict(plain=(plain["sha256"], plain["final_state"]),
                             product=(product["sha256"], product["final_state"]), scaled=SCALED)


def _float(x):
    need(type(x) is float and isfinite(x))
    return x


def _le(x, y):
    return x <= y or isclose(x, y, rel_tol=1e-12, abs_tol=1e-24)


def validate_panel(panel, product):
    keys(panel, ("median", "signed", "spread", "strict"))
    rows = panel["median"]
    keys(rows, [k for k in POINTS if product or k != "comparison"])
    for row in rows.values():
        keys(row, ("total", "main", "joint", "main_ratio", "joint_ratio"))
        total = _float(row["total"])
        ratios = [row["main_ratio"], row["joint_ratio"]]
        need((ratios[0] is None) == (ratios[1] is None))
        for field, ratio in zip(("main", "joint"), ratios, strict=True):
            val = _float(row[field])
            need(0 <= val and 0 <= total and _le(val, total))
            if ratio is not None:
                need(total > 0 and 0 <= _float(ratio) <= 1+1e-12 and (ratio == 0) == (val == 0))
    # The writer is causal with 255 predecessors. Each of these edits is
    # the final token on its page. Only 2 of the 32 selected slots change.
    a, b = rows["historical"], rows["edited"]
    need(isclose(a["main"]*4, b["main"], rel_tol=1e-12, abs_tol=1e-24))
    need(all(_le(r["joint"], r["total"]*1e-12) for r in (a, b)))
    gap = rows["margin"]
    signed, spread = _float(panel["signed"]), _float(panel["spread"])
    # Median absolute interaction bounds absolute median signed interaction.
    # The energy identity in run.split is per quartet, not an identity of medians.
    need(_le(abs(signed), gap["joint"]) and _le(max(gap["main"], gap["joint"]), spread)
         and _le(spread, gap["total"]) and spread >= 0)
    strict = panel["strict"]
    need(type(strict) is int and 0 <= strict <= 24 and (strict <= 12 or signed > 0))


def verify(data):
    keys(data, ("version", "dependencies", "captures", "generated", "seed", "updates",
                "prefix", "device", "records"))
    need(data["version"] == "edit-signal-report-v1" and data["generated"] is True
         and data["dependencies"] == PINS and data["device"] == "cpu")
    for k, v in (("seed", 42), ("updates", 192), ("prefix", 640)):
        need(type(data[k]) is int and data[k] == v)
    start, fits = parents()
    pins, records = data["captures"], data["records"]
    keys(pins, CONDITIONS)
    keys(records, CONDITIONS)
    for name in CONDITIONS:
        item = records[name]
        keys(item, ("version", "condition", "protocol", "start", "end", "source", "families",
                    "initial", "final"))
        need(item["version"] == "two-edit-signal-v1" and item["condition"] == name
             and item["protocol"] == PINS["edit_signal/DESIGN.md"] and item["start"] == start
             and (item["source"], item["end"]) == fits[name]
             and type(item["families"]) is int and item["families"] == 24)
        for when in ("initial", "final"):
            validate_panel(item[when], name != "plain")
        need(item["final"]["strict"] == 0)
        need(sha256(canonical(item)).hexdigest() == pins[name])
    need(records["product"]["initial"] == records["scaled"]["initial"])
    for k in ("historical", "edited", "exact"):
        need(records["plain"]["initial"]["median"][k] == records["product"]["initial"]["median"][k])


def report(inputs, pins):
    need(len(inputs) == len(pins) == 3 and all(type(h) is str and re.fullmatch("[a-f0-9]{64}", h)
                                               for h in pins) and len(set(pins)) == 3)
    records = {k: read(path, h) for k, path, h in zip(CONDITIONS, inputs, pins, strict=True)}
    data = dict(version="edit-signal-report-v1", dependencies=PINS.copy(),
                captures=dict(zip(CONDITIONS, pins, strict=True)), generated=True, seed=42,
                updates=192, prefix=640, device="cpu", records=records)
    verify(data)
    return data


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--inputs", nargs=3, required=True, type=Path)
    parser.add_argument("--sha256", nargs=3, required=True)
    args = parser.parse_args()
    print(canonical(report(args.inputs, args.sha256)).decode(), end="")
