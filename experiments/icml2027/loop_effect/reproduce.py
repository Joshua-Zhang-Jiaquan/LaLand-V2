"""Second calculation of every paired estimate from the recorded document sums.

No neural or worker imports. Directly select documents for each draw and
calculate ratios after pooling the numerator and denominator separately.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ARMS = ("bypass", "project", "one", "two")
RMS = ("plan_rms", "project_rms", "first_rms", "second_rms")
DIFF = (
    ("two", "one"),
    ("two", "project"),
    ("two", "bypass"),
    ("one", "project"),
    ("project", "bypass"),
)
LANG = ("english", "chinese")
LENGTHS = ("4096", "16384")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def direct(data):
    groups, width, columns = data.shape
    ids = np.random.default_rng(20261230).integers(0, width, size=(groups, 10000, width))
    totals = np.zeros((groups, 10001, columns), dtype=np.float64)
    for i, pick in enumerate(ids):
        totals[i, 0] = np.sum(data[i], axis=0)
        for j in range(0, 10000, 100):
            totals[i, 1 + j : 101 + j] = data[i, pick[j : j + 100]].sum(axis=1)
    return totals


def verify(record, x, *, critical=False):
    require(x.shape == (10001,) and np.isfinite(x).all(), "missing estimate")
    v = sorted(x[1:].tolist())
    # 2.5% and 97.5% linear percentiles in a sample of 10,000.
    lo = v[249] * 0.025 + v[250] * 0.975
    hi = v[9749] * 0.975 + v[9750] * 0.025
    original = record["ci95"]
    observed = np.array([record["estimate"], *original])
    require(
        observed.shape == (3,) and np.max(np.abs(observed - [x[0], lo, hi])) < 1e-10,
        "different paired interval",
    )
    if critical:
        require(
            (lo > 0) == (original[0] > 0) and (hi < 0) == (original[1] < 0), "primary sign drift"
        )
    return 1


def outcomes(target, cols, *, critical=False):
    changes = {a + "_minus_" + b: cols[:, ARMS.index(a)] - cols[:, ARMS.index(b)] for a, b in DIFF}
    require(
        set(target["arms"]) == set(ARMS) and set(target["contrasts"]) == set(changes),
        "intervention set",
    )
    count = sum(verify(target["arms"][name], cols[:, i]) for i, name in enumerate(ARMS))
    for key, x in changes.items():
        count += verify(target["contrasts"][key], x, critical=critical and key == "two_minus_one")
    return count


def language(short, full, report):
    domains = (*LANG, "math", "qa")
    panels = {}
    for docs, n in zip((short, full), LENGTHS, strict=True):
        require(len(docs) == 256, "missing text")
        names = [(row["domain"], row["index"]) for row in docs]
        require(names == [(d, i) for d in domains for i in range(64)], "wrong text order")
        vectors = []
        for doc in docs:
            cell = doc[n]
            vectors.append(
                [cell["loss"][k] / 256 for k in ARMS]
                + [cell["first"][k] / 8 for k in ARMS]
                + [cell["rms"][k] for k in RMS]
            )
        panels[n] = direct(np.asarray(vectors).reshape(4, 64, 12)) / 64
    panels["change"] = panels["4096"] - panels["16384"]
    count = 0
    for n, samples in panels.items():
        block = report["short_minus_full"] if n == "change" else report["lengths"][n]
        for i, domain in enumerate((*domains, None)):
            x = samples.mean(0) if domain is None else samples[i]
            row = block["overall"] if domain is None else block["domains"][domain]
            size = 256 if domain is None else 64
            require(
                row["documents"] == size and row["tokens"] == 256 * size, "wrong text denominator"
            )
            count += outcomes(row["loss"], x[:, :4], critical=domain is None and n == "16384")
            count += outcomes(row["first"], x[:, 4:8])
            if n != "change":
                for k, r in enumerate(RMS):
                    count += verify(row["rms"][r], x[:, 8 + k])
    require(count == 310, "missing text intervals")
    return count


def query_vector(a):
    return np.array(
        [1.0, a["tokens"]]
        + [a["scores"][arm][name] for name in ("first", "exact", "loss") for arm in ARMS]
    )


def group(scores, meta, documents):
    require(
        meta["documents"] == documents
        and meta["queries"] == scores[0, 0]
        and meta["tokens"] == scores[0, 1],
        "generation denominators",
    )
    count = 0
    for i, k in enumerate(("first", "exact", "loss")):
        denominator = scores[:, 1 if k == "loss" else 0]
        count += outcomes(meta[k], scores[:, 2 + i * 4 : 6 + i * 4] / denominator[:, None])
    return count


def generation(linked, single, report):
    tasks = ("span", "related", "math", "update")
    vectors = []
    for d in LANG:
        for task in tasks:
            docs = [doc for doc in linked if doc["domain"] == d and doc["task"] == task]
            require(
                len(docs) == 4 and all(len(doc["answers"]) == 16 for doc in docs),
                "wrong linked strata",
            )
            vectors.append([sum(map(query_vector, doc["answers"])) for doc in docs])
    sims = direct(np.asarray(vectors))
    tables = report["linked"]
    count = group(sims.sum(0), tables["overall"], 32)
    for i, d in enumerate(LANG):
        count += group(sims[4 * i : 4 * i + 4].sum(0), tables["languages"][d], 16)
    for i, t in enumerate(tasks):
        count += group(sims[i] + sims[i + 4], tables["tasks"][t], 8)
    columns = {}
    for condition in ("intact", "removed"):
        raw = np.stack([query_vector(doc[condition]) for doc in single])
        columns[condition] = direct(raw.reshape(2, 20, 14))
    delta = columns["intact"] - columns["removed"]
    require(np.all(delta[:, :, :2] == 0), "unpaired answer lengths")
    delta[:, :, :2] = columns["intact"][:, :, :2]
    columns["intact_minus_removed"] = delta
    for condition, values in columns.items():
        table = report["single"][condition]
        count += group(values.sum(0), table["overall"], 40)
        for i, d in enumerate(LANG):
            count += group(values[i], table["languages"][d], 20)
    require(count == 432, "missing generation intervals")
    return count


def read(path, pin):
    require(path.is_file() and not path.is_symlink(), "missing regular file")
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == pin, "receipt mismatch")
    return json.loads(data)


def restore(folder, source, pin):
    mark = read(folder / "complete.json", pin)
    raw = read(folder / "progress.json", mark["progress"])
    require(mark["source"] == raw["source"] == source, "different source")
    rows = raw["rows"]
    require(all(i == r["unit"] for i, r in enumerate(rows)), "misordered rows")
    return rows


def recompute(row, folders, pins):
    table = row["results"]
    parts = ("generation",) if "linked" in table else LENGTHS
    require(
        table["draws"] == 10000
        and table["seed"] == 20261230
        and set(row["sources"]) == set(parts)
        and row["seals"] == dict(zip(parts, pins, strict=True)),
        "different registered inputs",
    )
    packs = []
    for part, digest, folder in zip(parts, pins, folders, strict=True):
        source = row["sources"][part]
        require(
            source["part"] == part
            and source["split"] == "development"
            and source["scheduled_training"] is False,
            "wrong scope",
        )
        packs.append(restore(folder, source, digest))
    if parts == LENGTHS:
        short, full = packs
        for a, b in zip(short, full, strict=True):
            require(a["label"] == b["label"] == "text" and a["key"] == b["key"], "unpaired text")
        return language(
            *([doc for unit in pack for doc in unit["result"]] for pack in packs), table
        )
    items = packs[0]
    require(
        [u["label"] for u in items] == ["linked"] * 32 + ["single"] * 40, "wrong query inventory"
    )
    return generation([r["result"] for r in items[:32]], [r["result"] for r in items[32:]], table)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--aggregate", type=Path, required=True)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--packets", nargs="+", type=Path, required=True)
    parser.add_argument("--complete", nargs="+", required=True)
    a = parser.parse_args()
    print(
        recompute(read(a.aggregate, a.digest), a.packets, a.complete),
        "paired estimates and intervals reproduced",
    )


if __name__ == "__main__":
    main()
