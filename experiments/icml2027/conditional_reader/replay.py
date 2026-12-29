"""Verify completed development artifacts. Optional CPU replay of both raw-ID routes."""

import argparse
import json
import math
from pathlib import Path

from bridge_probe.conditional import ConditionalIndex
from data import check
from evaluation import development as dev, linked, route_replay as sealed
from . import VERSION, panel, report, receipts


def _route(row, index, support):
    decision = index.compare_routes()
    check(
        row["prefix_pages"] == index.size
        and row["support"] == support
        and list(decision.lexical) == row["lexical"]["pair"]
        and list(decision.protected) == row["protected"]["pair"],
        "development prefix replay diverged",
    )


def verify_inputs(raw, data):
    for row, (identity, x, annotations) in zip(
        raw["linked"], linked.documents(data, 0, 1), strict=True
    ):
        check(
            identity == {k: row[k] for k in ("id", "domain", "task", "fingerprint")},
            "linked input mismatch",
        )
        index = ConditionalIndex()
        start = 0
        for answer, ann in zip(row["answers"], annotations, strict=True):
            cut, end = ann["answer"]
            index.extend(x[start:cut])
            support = {
                k: p // 16
                for k, p in zip(panel.ROLES[identity["task"]], ann["evidence"], strict=True)
            }
            _route(answer, index, support)
            check(answer["tokens"] == end - cut, "answer length mismatch")
            start = cut
    docs = dev.panel(data)
    for row in raw["single"]:
        d, j = linked.LANGUAGES.index(row["identity"]["domain"]), row["identity"]["id"]
        ident, prefixes, _, pos = panel.single_inputs(docs[d, j], d, j)
        check(ident == row["identity"], "single-key input mismatch")
        for name, x in zip(panel.CONDITIONS, prefixes, strict=True):
            index = ConditionalIndex().extend(x)
            _route(row["scores"][name], index, panel.single_support(name, pos, index.size))


def _matches(left, right):
    return math.isclose(left, right, abs_tol=1.0e-5, rel_tol=1.0e-6)


def match_lexical(raw, earlier):
    """Check the native lexical arm against a previously completed route audit."""
    for doc, ref in zip(raw["linked"], earlier["linked"], strict=True):
        check(
            all(doc[k] == ref[k] for k in ("id", "domain", "task", "fingerprint")),
            "unmatched reference",
        )
        for new, old in zip(doc["answers"], ref["answers"], strict=True):
            value = new["lexical"]
            ranks = value["rank"]
            required = [ranks[k] for k in panel.ROLES[doc["task"]] if k != "stale"]
            check(
                new["query"] == old["query"]
                and new["tokens"] == old["tokens"]
                and sum(v > 0 for v in required) == old["selected"]
                and int(1 in required) == old["first_required"]
                and int(required[0] == 1) == old["first_evidence"]
                and ("reply" not in ranks or int(ranks["reply"] == 1) == old["reply_first"])
                and ("stale" not in ranks or int(ranks["stale"] == 1) == old["stale_first"])
                and set(value["score"]) == set(old["learned"])
                and all(_matches(v, old["learned"][k]) for k, v in value["score"].items()),
                "lexical linked reference mismatch",
            )
    expected = {(r["domain"], r["id"]): r for r in earlier["trials"]}
    check(len(earlier["trials"]) == len(expected) == 40, "need all 40 original trials")
    for doc in raw["single"]:
        ident = doc["identity"]
        ref = expected[(ident["domain"], ident["id"])]
        primary = doc["scores"]["original"]["lexical"]
        check(
            ref["span"] == 16384
            and ref["source"] == ident["source"]
            and ref["first"] == primary["score"]["first"]
            and ref["hit"] == int(primary["rank"]["reply"] > 0)
            and _matches(ref["nll"], primary["score"]["first_nll"])
            and ref["stale"] == doc["scores"]["latest"]["lexical"]["score"]["stale"]
            and all(
                ref["exact" if name == "original" else name] == row["lexical"]["score"]["exact"]
                for name, row in doc["scores"].items()
            ),
            "single-key lexical mismatch",
        )


def readback(directory, digest, *, data=None, reference=None):
    code = receipts.sources()
    files = sealed._receipt(directory, digest)
    check(set(files) == {"index.json", "000/complete.json"}, "unexpected root inventory")
    index = sealed._artifact(directory, "index.json", files)
    check(
        index["split"] == "development"
        and index["protocol"] == VERSION
        and index["sources"] == code
        and len(index["entries"]) == 1,
        "wrong conditional protocol",
    )
    entry = index["entries"][0]
    check(
        entry["directory"] == "000"
        and entry["checkpoint"] == receipts.EXPECTED
        and entry["complete"] == files["000/complete.json"],
        "changed paired identity",
    )
    child = directory / "000"
    inventory = sealed._receipt(child, entry["complete"])
    check(
        set(inventory) == {"aggregate.json", "rows.json"}
        and inventory["aggregate.json"] == entry["aggregate"],
        "wrong child inventory",
    )
    result = sealed._artifact(child, "aggregate.json", inventory)
    raw = sealed._artifact(child, "rows.json", inventory)
    worker = result["worker"]
    check(
        result["split"] == "development"
        and result["protocol"] == VERSION
        and result["exploratory"] is True
        and result["sources"] == code
        and result["checkpoint"] == receipts.EXPECTED
        and set(worker) == {"world", "device", "precision", "torch", "cuda"}
        and worker["device"] == "H100"
        and worker["precision"] == "bf16"
        and 1 <= worker["world"] <= 8,
        "wrong worker identity",
    )
    computed = report.summarize(raw)
    check(
        result["results"] == computed and computed["paired_inputs"] == entry["paired_inputs"],
        "metrics failed independent replay",
    )
    if data is not None:
        verify_inputs(raw, data)
    if reference is not None:
        prior = sealed.readback(Path(reference[0]), reference[1])
        selected = [p for r, p in prior if r["checkpoint"]["sha256"] == receipts.CHECKPOINT]
        check(len(selected) == 1, "expected one matching prior lexical checkpoint")
        match_lexical(raw, selected[0])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run", nargs=2, metavar=("OUT", "COMPLETE_SHA256"), required=True)
    parser.add_argument(
        "--data", type=Path, help="optionally reconstruct the development routes on CPU"
    )
    parser.add_argument(
        "--reference-run", nargs=2, metavar=("PRIOR_LEXICAL_OUT", "PRIOR_COMPLETE_SHA256")
    )
    args = parser.parse_args()
    result = readback(Path(args.run[0]), args.run[1], data=args.data, reference=args.reference_run)
    print(
        json.dumps(
            dict(
                verified=True,
                paired_inputs=result["results"]["paired_inputs"],
                routes=args.data is not None,
                matched_lexical=args.reference_run is not None,
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
