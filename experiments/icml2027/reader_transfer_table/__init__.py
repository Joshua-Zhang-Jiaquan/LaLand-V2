"""Check public paired query summaries without loading models or individual scores."""

import json
from hashlib import sha256
from math import isfinite
from pathlib import Path

from boundary_snapshot import pin
from restart_audit import ARMS, check, digest, file_hash
from source_131.table import PINS, read

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "reader_transfer_131"
DESIGN = "6a6093f22d779ee06918eea1080f56a03178890d24766e5093cddb579fbebb8f"
DATES = {"first": 10882, "primary": 11394, "change": None}
REGIONS = ("all", "first", "later")
GROUPS = {"flat": ("F1", "F2"), "hierarchy": ("H1", "H2")}
DIFF = "hierarchy_minus_flat"
TERMS = ("trained", "shared_one", "inference")
FIELDS = dict(short="short", intact="full", exchange="donated", length="length", identity="identity")
TREE = [a + ".native" for a in ARMS] + [f"{g}.{t}" for g in (*GROUPS, DIFF) for t in TERMS]
KEYS = {f"{m}.{a}.{k}" for m in ("live", "off") for a in TREE for k in FIELDS}


def criteria(group):
    arm = GROUPS[group][1]
    return (f"live.{group}.trained.intact", f"live.{arm}.native.length",
            f"live.{arm}.native.identity", f"live.{group}.trained.length",
            f"live.{group}.trained.identity")


def unique(pairs):
    check(len(pairs) == len(dict(pairs)), "duplicate field")
    return dict(pairs)


def anchors(cards):
    fixed = read(ROOT / "fixed_131/evidence/step-11394.json",
                 "8460acda1985f0a23f3fecb0f456c8d8db1373ef052a8d3458025bc6706f21cc")
    folder = ROOT / "source_131/evidence"
    refs = {"change": read(folder / "change-11394.json",
                           "a655343f8159305cd2d71da3965d5f8ec0152418a170bdf8124804ecc013b670")}
    check(set(cards) == {"10882", "11394"}, "wrong steps")
    pins = []
    for label, step in list(DATES.items())[:2]:
        src = refs[label] = read(folder / f"step-{step}.json", PINS[step])
        card = cards[str(step)]
        check(set(card) == {"ordered", "arms"} and set(card["arms"]) == set(ARMS)
              and card["ordered"] == src["ordered"] == cards["10882"]["ordered"], "routing")
        for arm, item in card["arms"].items():
            reader = fixed["readers"][str(step)][arm]
            expected = dict(arm=arm, step=step, checkpoint=reader["checkpoint"])
            if arm == "F2":
                check(src["binding"]["checkpoint"] == reader["checkpoint"], "F2 checkpoint mismatch")
                expected.update(source=PINS[step], receipt=src["receipt"])
            else:
                expected.update(boundary=reader["boundary"], chain=reader["decision"],
                                evidence=item["evidence"], receipt=item["receipt"])
                pins.append(item["evidence"])
            pins.append(item["receipt"])
            check(digest(item) == digest(expected), "checkpoint, gate or archive mismatch")
    check(all(map(pin, pins)) and len(set(pins)) == 14, "invalid or duplicated receipts")
    return {label: r["results"]["effects"] for label, r in refs.items()}


def means(row):
    return row["mean"], row["by_domain"]["en"], row["by_domain"]["math"]


def close(x, y):
    check(abs(x - y) <= 2e-12, "inconsistent paired estimates")


def estimate(row, level):
    check(set(row) == {"mean", "ci95", "by_domain", "positive", "negative", "ties"}
          and set(row["by_domain"]) == {"en", "math"} and type(row["ci95"]) is list
          and len(row["ci95"]) == 2, "missing statistics")
    vals = (*means(row), *row["ci95"])
    check(all(type(x) is float and isfinite(x) for x in vals) and vals[3] <= vals[4]
          and (not level or min(vals) >= 0), "invalid loss or interval")
    close(vals[0], (vals[1] + 11 * vals[2]) / 12)
    p, n, t = (row[k] for k in ("positive", "negative", "ties"))
    check(all(type(v) is int and v >= 0 for v in (p, n, t)) and p + n + t == 36
          and (p or max(vals) <= 1.001e-12) and (n or min(vals) >= -1.001e-12)
          and (p < 36 or min(vals) > 0) and (n < 36 or max(vals) < 0)
          and (not level or n == 0), "pair signs")


def diff(out, a, b, sign=1):
    for answer, left, right in zip(means(out), means(a), means(b)):
        close(answer, sign * (left - right))


def identities(rows, ref):
    for mode in ("live", "off"):
        for model in TREE:
            short, intact, swap, length, identity = (rows[f"{mode}.{model}.{k}"] for k in FIELDS)
            sign = 1 if model.endswith(".native") else -1
            diff(length, short, intact, sign)
            diff(identity, swap, intact, sign)
        for key, old in FIELDS.items():
            for alias, suffix in (("F2.native", ""), ("flat.inference", "feedback_")):
                row = rows[f"{mode}.{alias}.{key}"]
                prior = ref[f"{mode}_{suffix}{old}"]
                for a, b in zip((*means(row), *row["ci95"]), (*means(prior), *prior["ci95"])):
                    close(a, b)

            def get(group, term):
                return rows[f"{mode}.{group}.{term}.{key}"]

            for family, (one, two) in GROUPS.items():
                diff(get(family, "trained"), get(one, "native"), get(two, "native"),
                     -1 if key in ("length", "identity") else 1)
                diff(get(family, "shared_one"), get(family, "trained"), get(family, "inference"))
            for term in TERMS:
                diff(get(DIFF, term), get("hierarchy", term), get("flat", term))


def verify(d):
    files = [file_hash(SRC / name) for name in ("report.py", "effects.py", "capture.py")]
    fixed = dict(version="reader-transfer-131-summary-v1", split="training", seed=42,
                 design=DESIGN, implementation=digest(files), precision="CPU BF16", paired_draws=10000,
                 domains=dict(en=3, math=33), pairs=36, targets=18432, eligible_for_selection=False)
    check(set(d) == {*fixed, *DATES, "anchors", "exploratory_criteria", "numpy"}
          and digest({k: d[k] for k in fixed}) == digest(fixed) and file_hash(SRC / "DESIGN.md") == DESIGN
          and type(d["numpy"]) is str and d["numpy"].strip(), "scope, code or selection")
    refs = anchors(d["anchors"])
    for label in DATES:
        panel = d[label]
        check(set(panel) == set(REGIONS), "missing region")
        for region, rows in panel.items():
            check(set(rows) == KEYS, "missing comparison")
            for k, r in rows.items():
                estimate(r, label != "change" and ".native." in k and k.split(".")[-1] in ("short", "intact", "exchange"))
            identities(rows, refs[label][region])
        for k in KEYS:
            for a, b, c in zip(*(means(panel[s][k]) for s in REGIONS)):
                close(a, (b + 31 * c) / 32)
    for region in REGIONS:
        for k in KEYS:
            diff(*(d[label][region][k] for label in ("change", "primary", "first")))
    flags = {}
    for group in GROUPS:
        x = flags[group] = {k: d["primary"]["all"][k]["ci95"][0] > 0 for k in criteria(group)}
        x["all_five"] = all(x.values())
    check(digest(flags) == digest(d["exploratory_criteria"]), "incorrect five-way rule")
    return d


def load(path, expected):
    check(pin(expected) and path.is_file() and not path.is_symlink(), "supply an aggregate and witness")
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == expected, "wrong aggregate SHA-256")
    try:
        return verify(json.loads(raw, object_pairs_hook=unique))
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("incomplete aggregate") from exc
