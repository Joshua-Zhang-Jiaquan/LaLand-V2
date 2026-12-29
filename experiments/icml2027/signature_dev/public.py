"""Independent public checks on switched outcomes. No private key table or model imports."""

from hashlib import sha256
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCREENS = HERE.parents[2] / "results/icml2027/screens"
CELLS = ("neural", "always", "affine", "lookup")
RULES = ("affine", "lookup")
BASE = dict(neural="protected_neural", always="protected_copy")
EFFECTS = {
    "affine_minus_neural",
    "affine_minus_always",
    "lookup_minus_neural",
    "lookup_minus_always",
    "lookup_minus_affine",
}
FILES = ("__init__.py", "worker.py", "generation.py", "decisions.py", "independent.py")
GENERATION = "411b199bd935257cc879839c435e3d2da9d7579a311f4ecc7c176b0e1aa060a5"
PIN = "5e2e1f85af52f5c0e141fae0e25e0d9ae9ea393873b6696660d2946bc9594e92"


def need(test, msg):
    if not test:
        raise ValueError(msg)


def digest(value):
    return sha256(
        json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(file, pin):
    raw = file.read_bytes()
    need(sha256(raw).hexdigest() == pin, "unverified receipt")
    return json.loads(raw)


def provenance(row, kind, pin):
    src = row["source"]
    need(
        set(row) == {"source", "results"}
        and digest(src) == pin
        and src["family"] == kind
        and src["protocol"] == "lookup-offline-paired-v1"
        and src["split"] == "development"
        and src["eligible_for_nomination"] is False
        and src["scheduled_training"] is False
        and src["exploratory"] is True
        and src["draws"] == 10000
        and src["seed"] == 20261229
        and src["design"] == sha(HERE / "DESIGN.md")
        and src["implementation"] == digest({k: sha(HERE / k) for k in FILES}),
        "source or scope",
    )
    training = read(SCREENS / "signature-gate.json", src["training_sha256"])
    need(training["private_fit_sha256"] == src["gate"], "wrong gate")
    return read(SCREENS / ("shared-" + kind + ".json"), src["paired_sha256"])["results"]


def close(x, y):
    need(
        type(x) in (int, float) and type(y) in (int, float) and abs(x - y) < 1e-10,
        "different rates",
    )


def bounded(x, n):
    need(type(x) is int and 0 <= x <= n, "bad count")
    return x


def coverage(data, n):
    need(bounded(data["queries"], n) == n, "wrong population")
    eligible = bounded(data["eligible"], n)
    seen = bounded(data["seen_eligible"], eligible)
    for rule in RULES:
        x = data[rule]
        count = bounded(x["accepted"], eligible)
        hits = bounded(x["seen"], min(seen, count))
        signatures = bounded(x["distinct"], count)
        need(
            bool(count) == bool(signatures)
            and count - hits <= eligible - seen
            and (rule != "lookup" or hits == count),
            "malformed support",
        )
    return data


def finite(x):
    need(set(x) == {"estimate", "ci95"}, "wrong metric")
    lo, hi = x["ci95"]
    need(
        math.isfinite(x["estimate"]) and math.isfinite(lo) and math.isfinite(hi) and lo <= hi,
        "nonfinite or unordered interval",
    )
    return x["estimate"]


def metric(record, parent):
    cells = record["cells"]
    need(set(cells) == set(CELLS) and set(record["contrasts"]) == EFFECTS, "wrong contrasts")
    means = {k: finite(v) for k, v in cells.items()}
    for cell, name in BASE.items():
        orig = parent["cells"][name]
        close(means[cell], finite(orig))
        for x, y in zip(cells[cell]["ci95"], orig["ci95"], strict=True):
            close(x, y)
    for k, v in record["contrasts"].items():
        a, b = k.split("_minus_")
        close(finite(v), means[a] - means[b])
    return means


def tree(data, parent):
    if "metrics" not in data:
        need(set(parent) == set(data), "missing cut")
        return {k: tree(v, parent[k]) for k, v in data.items()}
    need(
        data["documents"] == parent["documents"]
        and data["queries"] == parent["queries"]
        and set(data["metrics"]) == set(parent["metrics"]),
        "wrong denominators",
    )
    return {k: metric(v, parent["metrics"][k]) for k, v in data["metrics"].items()}


def counts(table, n, rates):
    need(bounded(table["queries"], n) == n, "population mismatch")
    actual = {k: bounded(table[k + "_exact"], n) for k in CELLS}
    if rates:
        for k in CELLS:
            close(actual[k] / n, rates[k])
    for rule in RULES:
        total = bounded(table[rule], n)
        need(
            bounded(table[rule + "_correct_address"], n)
            + bounded(table[rule + "_wrong_address"], n)
            == total,
            "acceptance accounting",
        )
    for name in EFFECTS:
        a, b = name.split("_minus_")
        wins = bounded(table[name + "_wins"], min(actual[a], n - actual[b]))
        losses = bounded(table[name + "_losses"], min(actual[b], n - actual[a]))
        need(wins - losses == actual[a] - actual[b], "unpaired exact rates")
        if b in ("neural", "always"):
            limit = table[a] if b == "neural" else n - table[a]
            need(wins + losses <= limit, "change outside switched questions")


def generation(row):
    parent = provenance(row, "generation", PIN)
    raw = row["results"]
    need(
        set(raw) == {"totals", "coverage", "linked", "single", "tasks", "conditions"},
        "wrong result",
    )
    tasks = tree(raw["linked"], parent["linked"])
    cases = tree(raw["single"], parent["single"])
    for panel, size, field, metrics, slice_n in (
        ("linked", 512, "tasks", tasks["tasks"], 128),
        ("single", 240, "conditions", cases, 40),
    ):
        total = raw["totals"][panel]
        cov = coverage(raw["coverage"][panel], size)
        counts(total, size, tasks["overall"]["exact"] if panel == "linked" else None)
        need(all(total[k] == cov[k]["accepted"] for k in RULES), "activation mismatch")
        cuts = raw[field]
        need(set(cuts) == set(metrics) - {"net", "net_by_language"}, "missing group")
        for key, block in cuts.items():
            counts(block, slice_n, metrics[key]["exact"])
            need(set(block) == set(total), "unregistered counts")
        for name, count in total.items():
            need(sum(v[name] for v in cuts.values()) == count, "unmatched group counts")
    for k in CELLS:
        close(
            cases["net"]["net_exact"][k],
            cases["original"]["exact"][k] - cases["removed"]["exact"][k],
        )
        close(
            tasks["overall"]["exact"][k], sum(v["exact"][k] for v in tasks["domains"].values()) / 2
        )
    exact = raw["linked"]["overall"]["metrics"]["exact"]["contrasts"]
    net = raw["single"]["net"]["metrics"]["net_exact"]["contrasts"]
    return bool(
        exact["lookup_minus_affine"]["ci95"][0] > 0
        and exact["lookup_minus_neural"]["ci95"][0] > 0
        and net["lookup_minus_neural"]["estimate"] >= 0
    )


def load():
    return read(HERE / "generation.json", GENERATION)


if __name__ == "__main__":
    print("generation conditions alone met", generation(load()))
