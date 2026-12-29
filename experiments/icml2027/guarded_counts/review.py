"""Reconcile the two aggregate training records. No case data or model imports."""

from itertools import combinations
import math
from pathlib import Path

from prefix_counts import review as prior
from prefix_counts.review import digest, integer, match, need, read, sha

HERE = Path(__file__).resolve().parent
FILES = ("__init__.py", "packets.py", "score.py", "worker.py")
ARMS = ("native", "raw", "guarded", "shuffle")
ROLES = ("first", "second")
FIELDS = {"row", "doc", "hash", "prefix"}
SOURCE = "8f001d2809a2d420444ba1c84b79b008e32b8d24a3a0c9a45d8a86be5e981c34"
OUT = "8ba6cac172f10b8dff97844d1ea17b37ac4fcc2c7f4f25033e33102dce35fbad"


def provenance(row):
    src = row["source"]
    need(
        digest(src) == SOURCE
        and src["implementation"] == digest({k: sha(HERE / k) for k in FILES})
        and src["design"] == sha(HERE / "DESIGN.md")
        and src["precursor"] == prior.SOURCE
        and src["original_result"] == prior.OUT
        and src["split"] == "training"
        and src["theta"] == -1
        and src["binding"] == sha(HERE.parent / "confirmation_training/binding.py")
        and src["eligible_for_nomination"] is False
        and src["neural_checkpoint"] is False,
        "source or protocol",
    )
    old = read(prior.HERE / "evidence.json", prior.OUT)
    gate = prior.inputs(old)
    need(
        src["selector"] == old["source"]["selector"] and src["gate"] == gate["private_fit_sha256"],
        "changed reader",
    )
    inventory = read(HERE.parents[2] / "results/hl-block200/inventory.json", src["inventory"])[
        "verified"
    ]
    for i, role in enumerate(ROLES):
        release = src["packets"][role]
        need(
            release["seeds"] == [26001 + 2 * i, 26002 + 2 * i]
            and dict(
                start=7681 + 512 * i,
                release=release["release"],
                positions=67108864,
                labels=release["labels"],
            )
            in inventory,
            "training role",
        )
    audit = row["inventory"]
    groups = ("fit", "cal", "out", *ROLES)
    need(
        set(audit["distinct"]) == set(groups)
        and audit["shared"]
        == {a + "_vs_" + b: {k: 0 for k in FIELDS} for a, b in combinations(groups, 2)},
        "incomplete overlap audit",
    )
    for role, items in audit["distinct"].items():
        need(
            set(items) == FIELDS
            and items["row"] == 4096
            and all(integer(t, 67108864) > 0 for t in items.values())
            and (role in ROLES or items == gate["inventory"]["distinct"][role]),
            "wrong identities",
        )


def reversions(record, slots):
    counts = record["reverts"]
    need(set(counts) == set(ARMS[2:]), "missing control")
    for k in counts:
        integer(counts[k], slots)


def ordinary(record):
    reversions(record, 98304)
    for key, n in dict(
        rows=3072,
        blocks=24576,
        tokens=786432,
        active=98304,
        inactive=688128,
        seed=25094,
        draws=10000,
    ).items():
        need(integer(record[key], n) == n, "changed ordinary population")
    scores = record["scores"]
    prior.scores(scores, ARMS)
    need(set(record["paired"]) == {"native", "shuffle"}, "paired controls")
    for name, item in record["paired"].items():
        for k, factor in (("all", 1), ("active", 8)):
            match(item["change"], (scores["guarded"][k] - scores[name][k]) / factor)
        lo, hi = item["interval95"]
        need(
            type(lo) is float
            and type(hi) is float
            and math.isfinite(lo)
            and math.isfinite(hi)
            and lo <= hi
            and integer(item["lower_loss"], 3072) + integer(item["higher_loss"], 3072) <= 3072,
            "malformed paired estimates",
        )
    return all(v["interval95"][1] < 0 for v in record["paired"].values())


def section(data, n):
    scores = data["scores"]
    need(set(scores) == set(ARMS) and set(data["vs_native"]) == set(ARMS[1:]), "wrong arms")
    native = scores["native"]
    for arm, record in scores.items():
        need(
            set(record) == {"questions", "complete", "exact", "accepted_exact", "accepted_wrong"}
            and all(integer(v, n) == v for v in record.values())
            and record["questions"] == n
            and record["accepted_exact"] <= record["exact"] <= n - record["accepted_wrong"]
            and record["accepted_exact"] + record["accepted_wrong"] <= record["complete"],
            "wrong counts",
        )
        if arm == "native":
            continue
        delta = data["vs_native"][arm]
        need(
            integer(delta["wins"], n - native["exact"]) - integer(delta["losses"], native["exact"])
            == record["exact"] - native["exact"],
            "paired accounting",
        )
        if arm in ARMS[2:]:
            need(record == native and not any(delta.values()), "changed reader decision")


def linked(record, labels):
    need(
        record["labels"] == labels
        and record["slots"] == 65536
        and set(record["tasks"]) == set(prior.TASKS),
        "wrong query inventory",
    )
    reversions(record, 65536)
    section(record["all"], 16384)
    section(record["first"], 1024)
    for part in record["tasks"].values():
        n = integer(part["scores"]["native"]["questions"], 16384)
        need(n and n % 16 == 0, "wrong task count")
        section(part, n)
    for table in ("scores", "vs_native"):
        for arm, row in record["all"][table].items():
            for key, v in row.items():
                need(
                    record["first"][table][arm][key]
                    <= v
                    == sum(t[table][arm][key] for t in record["tasks"].values()),
                    "task or first-query accounting",
                )
    delta = record["all"]["vs_native"]["raw"]
    need(delta["wins"] + delta["losses"] <= record["reverts"]["guarded"], "too few changed slots")


def validate(row):
    need(
        set(row) == {"source", "inventory", "results", "four_negative_limits"}
        and set(row["results"]) == set(ROLES),
        "missing packet",
    )
    provenance(row)
    outcomes = []
    for role, value in row["results"].items():
        outcomes.append(ordinary(value["ordinary"]))
        linked(value["linked"], row["source"]["packets"][role]["labels"])
    need(row["four_negative_limits"] is all(outcomes), "incorrect direction")
    return row


def load():
    return validate(read(HERE / "evidence.json", OUT))


if __name__ == "__main__":
    print("four negative upper limits", load()["four_negative_limits"])
