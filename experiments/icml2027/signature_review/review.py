"""Verify the released totals without loading a model, any raw rows or the learned rules."""

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / "results/icml2027/screens/signature-gate.json"
EXPECTED = "2edc5a4d59dcfa3e79c4f9da8cf9c77dd6d7db6235d56f22238ca1baf2aad47e"
SOURCE = "3a9321506709bb0f9a810d07c0c0f60271f63c9a96808ff1eadc6c0a1a713c71"
FIT = "ce5626712e5b95b8c7bb80e7477670773b291acf5100cfd63727fb6272ef32bf"
RULES = ("affine", "lookup")
EVENTS = ("accepted_correct", "accepted_wrong")
KEYS = ("seen", "unseen")
PAIR = (*RULES, "both", "affine_only", "lookup_only", "neither", "lookup_minus_affine")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def counts(*values):
    check(all(type(x) is int and x >= 0 for x in values), "nonnegative integer counts required")


def code_hash(obj):
    raw = json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def pinned(path, digest):
    data = path.read_bytes()
    check(hashlib.sha256(data).hexdigest() == digest, "digest mismatch for " + path.name)
    return data


def provenance(data):
    check(
        data["split"] == "training"
        and data["exploratory"] is True
        and data["eligible_for_nomination"] is False
        and data["private_fit_sha256"] == FIT
        and code_hash(data["source"]) == SOURCE,
        "changed study or source",
    )
    source = data["source"]
    folder = ROOT / "experiments/icml2027/signature_gate"
    pinned(folder / "DESIGN.md", source["design"])
    pinned(REPORT.with_name("copy-calibration-training.json"), source["reader_software"])
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.glob("*.py")}
    check(code_hash(files) == source["source"], "changed rule implementation")
    inventory = json.loads(pinned(ROOT / "results/hl-block200/inventory.json", source["inventory"]))
    entries = {r["release"]: r for r in inventory["verified"]}
    check(len(entries) == len(inventory["verified"]) == 111, "inventory size")
    for role, start in (("fit", 1025), ("cal", 3329), ("out", 6401)):
        row = entries[source["training"][role]]
        check(row["start"] == start, "wrong packet")
        if role != "cal":
            check(row["labels"] == (data["fit"] if role == "fit" else data)["labels"], "labels")
    groups = data["inventory"]
    for role in ("fit", "cal", "out"):
        item = groups["distinct"][role]
        counts(*item.values())
        check(
            item["row"] == 4096 and min(item[k] for k in ("doc", "prefix", "hash")) > 0,
            "inventory counts",
        )
    for pair in ("fit_vs_cal", "fit_vs_out", "cal_vs_out"):
        item = groups["shared"][pair]
        counts(*item.values())
        check(item == dict(doc=0, prefix=0, hash=0, row=0), "shared inventory")
    fit = data["fit"]
    table = data["table"]
    counts(*fit.values(), *table.values())
    check(
        fit["positive"] <= fit["linked_complete"] <= fit["linked"] == 16384
        and fit["plain_complete"] <= fit["plain"] == 24576
        and 0 < table["keys"] <= fit["linked_complete"] + fit["plain_complete"]
        and table["packed_lookup_bytes"] == 20 * table["keys"],
        "fit totals or payload",
    )
    for key in RULES:
        rank = data["calibration"][key]
        counts(rank["above"], rank["tied"], rank["eligible"])
        check(
            rank["above"] <= 2
            and rank["above"] + rank["tied"] <= rank["eligible"] <= 3072
            and (
                rank["above_neutral"] is False
                or rank["above_neutral"] is True
                and rank["above"] + rank["tied"] >= 3
            ),
            "calibration rank",
        )
    check(len({data["calibration"][r]["eligible"] for r in RULES}) == 1, "unmatched calibration")


def compare(pair, total):
    counts(total, *(pair[k] for k in PAIR[:-1]))
    delta = pair["lookup_minus_affine"]
    check(
        set(pair) == set(PAIR)
        and type(delta) is int
        and delta == pair["lookup"] - pair["affine"]
        and all(pair[k] == pair[k + "_only"] + pair["both"] for k in RULES)
        and total == pair["lookup"] + pair["affine"] - pair["both"] + pair["neither"],
        "invalid paired counts",
    )
    return total - pair["neither"]


def decomposition(total, parts):
    for k in PAIR[:-2]:
        check(total[k] == sum(item[k] for item in parts), "inconsistent paired partitions")


def queries(group):
    n, eligible, good = (group[k] for k in ("queries", "eligible", "eligible_correct"))
    counts(n, eligible, good)
    check(good <= eligible <= n, "invalid eligible counts")
    for name, capacity in zip(EVENTS, (good, eligible - good), strict=True):
        check(compare(group[name], n) <= capacity, "too many accepted proposals")


def linked(data):
    full = data["all"]
    first = data["first_query"]
    keys = data["eligible_by_key"]
    tasks = data["by_task"]
    check(
        full["queries"] == 16384
        and first["queries"] == 1024
        and set(tasks) == {"related", "span", "math", "update"}
        and set(keys) == set(KEYS),
        "linked coverage",
    )
    for group in (full, first, *keys.values(), *tasks.values()):
        queries(group)
    check(
        all(g["queries"] > 0 and g["queries"] % 16 == 0 for g in tasks.values())
        and sum(g["queries"] for g in tasks.values()) == full["queries"]
        and all(g["queries"] == g["eligible"] for g in keys.values()),
        "task or key sizes",
    )
    for name in ("eligible", "eligible_correct"):
        check(
            first[name]
            <= full[name]
            == sum(g[name] for g in tasks.values())
            == sum(g[name] for g in keys.values()),
            "query partitions",
        )
    for event in EVENTS:
        check(
            all(first[event][k] <= full[event][k] for k in PAIR[:-1]), "first query exceeds total"
        )
        for groups in (tasks, keys):
            decomposition(full[event], [p[event] for p in groups.values()])
        check(keys["unseen"][event]["lookup"] == 0, "unseen lookup")
    for rule in RULES:
        buckets = data["accepted_by_support"][rule]
        check(
            set(buckets) == {"unseen", "one", "two_to_seven", "at_least_eight"}, "missing support"
        )
        for part in buckets.values():
            counts(*part.values())
            check(
                part["correct"] <= part["accepted"]
                and part["distinct_keys"] <= part["accepted"]
                and bool(part["distinct_keys"]) == bool(part["accepted"]),
                "support bounds",
            )
        for ref, parts in ((full, buckets.values()), (keys["unseen"], [buckets["unseen"]])):
            check(
                sum(p["correct"] for p in parts) == ref[EVENTS[0]][rule]
                and sum(p["accepted"] - p["correct"] for p in parts) == ref[EVENTS[1]][rule],
                "support partition",
            )
    check(
        data["contrast_per_query"] == full[EVENTS[0]]["lookup_minus_affine"] / 16384,
        "wrong primary contrast",
    )


def ordinary(data):
    n = data["documents"]
    union = data["activated_union"]
    lengths = data["by_length"]
    check(n == 3072 and set(lengths) == {"4096", "16384"}, "ordinary coverage")
    active = compare(union, n)
    counts_by_length = []
    for g in lengths.values():
        tot = g["activated_blocks"]
        docs = g["activated_documents"]
        key = g["eligible_by_key"]
        check(g["blocks"] == n * 8 and set(key) == set(KEYS), "wrong block strata")
        any_blocks = compare(tot, n * 8)
        any_docs = compare(docs, n)
        check(
            any_docs <= any_blocks <= 8 * any_docs
            and any_docs <= active
            and sum(record["blocks"] for record in key.values()) <= n * 8,
            "ordinary counts",
        )
        counts_by_length.append(any_docs)
        for record in key.values():
            compare(record["activated"], record["blocks"])
        decomposition(tot, [r["activated"] for r in key.values()])
        check(key["unseen"]["activated"]["lookup"] == 0, "unseen ordinary lookup")
        for k in RULES:
            check(
                docs[k] <= tot[k] <= 8 * docs[k]
                and docs[k] <= union[k]
                and tot["both"] <= 8 * docs["both"]
                and docs["both"] <= union["both"],
                "ordinary pairing",
            )
            ceiling = math.log(2) * tot[k] / (64 * n)
            check(
                math.isclose(g["nll_ceiling_per_suffix_token"][k], ceiling, rel_tol=1e-14),
                "mixture loss bound",
            )
    check(active <= sum(counts_by_length), "document union")
    for k in RULES:
        check(
            union[k] <= sum(g["activated_documents"][k] for g in lengths.values())
            and data["meets_two_document_target"][k] is (union[k] <= 2),
            "ordinary document target",
        )


def verify(data):
    provenance(data)
    linked(data["linked"])
    ordinary(data["ordinary"])


def read_report():
    return json.loads(pinned(REPORT, EXPECTED))


def main():
    data = read_report()
    verify(data)
    counts = data["linked"]["all"]
    print("Training only. Counts checked against", EXPECTED)
    for rule in RULES:
        print(
            rule,
            counts["accepted_correct"][rule],
            "correct,",
            counts["accepted_wrong"][rule],
            "wrong of",
            counts["queries"],
            "linked queries,",
            data["ordinary"]["activated_union"][rule],
            "of 3072 ordinary documents activated",
        )


if __name__ == "__main__":
    main()
