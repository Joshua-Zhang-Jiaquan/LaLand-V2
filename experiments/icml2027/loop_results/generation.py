"""Check the S21 generation aggregates and paired correctness transitions."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path

SCREENS = Path(__file__).resolve().parents[3] / "results/icml2027/screens"
G = "e9f426744cc0a466a01408dd92713496dd8caf6f7fa6e7a057cc9f711993fb7b"
SRC = "b9d1e8d3897a77cfa7d088886b3d2c3967b54dc98730a6b5f73c8c01eb1affcc"
RECEIPT = "d3bca0f97306ae24ab2c77e0553592f576141c69362a2fa68a59cb33a7326892"
ARMS = ("bypass", "project", "one", "two")
CONTRASTS = (
    "two_minus_one",
    "two_minus_project",
    "two_minus_bypass",
    "one_minus_project",
    "project_minus_bypass",
)
GROUPS = ("linked", "intact", "removed")
METRICS = ("first", "exact")


def need(value):
    if not value:
        raise ValueError("inconsistent S21 generation evidence")


def digest(value):
    return sha256(
        json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def encode(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()


def read(path, pin):
    need(path.is_file() and path.resolve() == path)
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == pin)
    return json.loads(raw)


def close(x, y):
    need(math.isfinite(x) and math.isfinite(y) and abs(x - y) < 1e-10)


def _group(cell, diff):
    n = cell["queries"]
    for name in (*METRICS, "loss"):
        m = cell[name]
        need(set(m["arms"]) == set(ARMS) and set(m["contrasts"]) == set(CONTRASTS))
        for key, rows in m.items():
            for k, v in rows.items():
                x = v["estimate"]
                lo, hi = v["ci95"]
                need(
                    set(v) == {"estimate", "ci95"}
                    and all(type(q) is float and math.isfinite(q) for q in (lo, x, hi))
                    and lo <= hi
                )
                if key == "contrasts":
                    after, before = k.split("_minus_")
                    close(x, m["arms"][after]["estimate"] - m["arms"][before]["estimate"])
                elif name in METRICS:
                    need((-1 if diff else 0) <= min(x, lo) and max(x, hi) <= 1)
                    close(x * n, round(x * n))
                elif not diff:
                    need(min(x, lo) >= 0)


def _check_parts(parts, full):
    for key in ("queries", "documents", "tokens"):
        need(sum(item[key] for item in parts.values()) == full[key])
    for metric in (*METRICS, "loss"):
        weight = "tokens" if metric == "loss" else "queries"
        for a in ARMS:
            close(
                sum(x[metric]["arms"][a]["estimate"] * x[weight] for x in parts.values()),
                full[metric]["arms"][a]["estimate"] * full[weight],
            )


def verify(r):
    need(
        set(r) == {"seals", "sources", "results"}
        and r["seals"] == {"generation": RECEIPT}
        and set(r["sources"]) == {"generation"}
        and digest(r["sources"]["generation"]) == SRC
    )
    doc = r["results"]
    need(doc["seed"] == 20261230 and doc["draws"] == 10000)
    need(set(doc["single"]) == {"intact", "removed", "intact_minus_removed"})
    need(set(doc["linked"]["tasks"]) == {"span", "related", "update", "math"})
    for group, data in {"linked": doc["linked"], **doc["single"]}.items():
        linked = group == "linked"
        need(set(data["languages"]) == {"english", "chinese"})
        overall = data["overall"]
        need(
            overall["documents"] == (32 if linked else 40)
            and overall["queries"] == (512 if linked else 40)
            and overall["tokens"] == (1999 if linked else 160)
        )
        _group(overall, group == "intact_minus_removed")
        for tag in ("languages", "tasks") if linked else ("languages",):
            for cell in data[tag].values():
                need(cell["queries"] == overall["queries"] // len(data[tag]))
                _group(cell, group == "intact_minus_removed")
            _check_parts(data[tag], overall)
    for lang in ("overall", "english", "chinese"):

        def group(k):
            x = doc["single"][k]
            return x[lang] if lang == "overall" else x["languages"][lang]

        for key in (*METRICS, "loss"):
            for a in ARMS:

                def estimate(k):
                    return group(k)[key]["arms"][a]["estimate"]

                close(estimate("intact_minus_removed"), estimate("intact") - estimate("removed"))


def load():
    r = read(SCREENS / "s21-loop-generation.json", G)
    verify(r)
    return r


def count(items):
    result = {}
    for key in METRICS:
        changes = {}
        for name in CONTRASTS:
            a, b = name.split("_minus_")
            delta = []
            for row in items:
                x, y = (row["scores"][k][key] for k in (a, b))
                need(type(x) is type(y) is int and x in (0, 1) and y in (0, 1))
                delta.append(x - y)
            changes[name] = dict(gains=delta.count(1), losses=delta.count(-1), ties=delta.count(0))
        result[key] = changes
    return result


def transitions(root):
    """Summarize the sealed packet without releasing individual answers or decisions."""
    seal = read(root / "complete.json", RECEIPT)
    raw = read(root / "progress.json", seal["progress"])
    need(raw["source"] == seal["source"] and digest(raw["source"]) == SRC)
    rows = raw["rows"]
    need(
        [r["label"] for r in rows] == ["linked"] * 32 + ["single"] * 40
        and [r["unit"] for r in rows] == list(range(72))
    )
    linked = [q for r in rows[:32] for q in r["result"]["answers"]]
    need(len(linked) == 512)
    groups = dict(linked=count(linked))
    for k in ("intact", "removed"):
        groups[k] = count([r["result"][k] for r in rows[32:]])
    return dict(reference=G, receipt=RECEIPT, groups=groups)


def audit(r, t):
    verify(r)
    need(t["reference"] == G and t["receipt"] == RECEIPT and set(t["groups"]) == set(GROUPS))
    for key, metrics in t["groups"].items():
        d = r["results"]
        z = (d["linked"] if key == "linked" else d["single"][key])["overall"]
        n = z["queries"]
        need(set(metrics) == set(METRICS))
        for metric, comparisons in metrics.items():
            need(set(comparisons) == set(CONTRASTS))
            for name, x in comparisons.items():
                need(
                    set(x) == {"gains", "losses", "ties"}
                    and all(type(v) is int and v >= 0 for v in x.values())
                    and sum(x.values()) == n
                )
                later, earlier = name.split("_minus_")
                a, b = [round(z[metric]["arms"][k]["estimate"] * n) for k in (later, earlier)]
                need(
                    x["gains"] <= min(a, n - b)
                    and x["losses"] <= min(b, n - a)
                    and x["gains"] - x["losses"] == a - b
                )


def published():
    side = read(
        SCREENS / "s21-loop-transitions.json",
        "34536bec68c17ef591aafb1bd31a9a37529e3df1534d5b3d342af1553304e135",
    )
    audit(load(), side)
    return side


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("--packet", type=Path)
    a = parser.parse_args()
    r = load()
    if a.packet:
        x = transitions(a.packet)
        audit(r, x)
        print(encode(x).decode(), end="")
    else:
        published()
        print("S21 generation aggregates and transitions verified")
