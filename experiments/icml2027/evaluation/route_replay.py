"""Read back sealed development run directories. No model or case discovery."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from data import check, read, sha, save
from . import lexical as audit, linked, route_position as position


def _receipt(directory, digest):
    file = directory / "complete.json"
    check(sha(file) == digest and not (directory / "running").exists(), "unfinished or changed run")
    marker = read(file)
    check(marker["split"] == "development", "development receipts only")
    return marker["files"]


def _artifact(root, name, files):
    file = root / name
    check(sha(file) == files[name], "changed scoring artifact")
    return read(file)


def _shard(report, extra):
    keys = (
        "protocol",
        "split",
        "panel",
        "tokenizer",
        "decoder",
        "region_metric",
        "routing_protocol",
        "routing",
        *extra,
    )
    return dict(rank=0, world=1, **{k: report[k] for k in keys})


def recompute(result, private, *, data=None):
    """Reconstruct each aggregate from its private scores. Optional development binding replay."""
    identity, old = result["checkpoint"], result["linked"]
    method = identity["retrieval"]
    base = identity["evaluator"]
    check(
        result["split"] == old["split"] == "development"
        and identity["model"] == "research"
        and identity["observer"] == audit.observer_id()
        and identity["route_evaluator"]
        == hashlib.sha256((base + identity["observer"]).encode()).hexdigest()
        and method == old["routing"]
        and result["world"] == old["world"],
        "unverified observer or source",
    )
    shard = _shard(old, ("oracle", "head_off"))
    report = audit.linked_aggregate([dict(shard, records=private["linked"])])
    report.pop("records")
    check(
        dict(report, world=result["world"]) == old, "linked aggregate differs from private scores"
    )
    expected = {"linked"}
    if "language" in result:
        expected |= {"language", "trials", "constructed"}
        language = result["language"]
        shard = _shard(language, ("span", "retrieve"))
        shard.update(
            rows=private["language"], trials=private["trials"], constructed=private["constructed"]
        )
        rebuilt = audit.aggregate([shard])
        if old["head_off"]:
            rebuilt["head_off_minus_live_nll"] = audit.frozen._head_effect(rebuilt["rows"])
        for k in ("rows", "trials", "constructed"):
            rebuilt.pop(k)
        check(
            language["routing"] == method
            and language["decoder"] == old["decoder"]
            and dict(rebuilt, world=result["world"]) == language,
            "language aggregate differs from private scores",
        )
    if "posthoc" in result:
        expected.add("posthoc")
        check("language" in result and result["language"]["retrieve"], "missing primary probes")
        replay = position.summarize(
            private["posthoc"], private["trials"], old["decoder"], bool(identity["copy_dim"])
        )
        check(replay == result["posthoc"], "post hoc aggregate differs from private scores")
        if data is not None:
            position.verify_inputs(private["posthoc"], data)
    check(private.keys() == expected, "unexpected private score inventory")


def readback(directory, digest, *, data=None):
    root = _receipt(directory, digest)
    index = _artifact(directory, "index.json", root)
    entries = index["entries"]
    check(
        index["split"] == "development"
        and entries
        and root.keys() == {"index.json", *(f"{i:03d}/complete.json" for i in range(len(entries)))},
        "incomplete root inventory",
    )
    output = []
    for i, entry in enumerate(entries):
        name = f"{i:03d}"
        check(
            entry["directory"] == name and root[name + "/complete.json"] == entry["complete"],
            "mismatched child commitment",
        )
        sub = directory / name
        files = _receipt(sub, entry["complete"])
        check(
            files.keys() == {"rows.json", "aggregate.json"}
            and files["aggregate.json"] == entry["aggregate"],
            "incomplete child inventory",
        )
        result = _artifact(sub, "aggregate.json", files)
        private = _artifact(sub, "rows.json", files)
        check(
            result["checkpoint"] == entry["checkpoint"]
            and ("posthoc" in result) == index["position"]
            and ("language" in result) == index["language"]
            and result.get("language", {}).get("retrieve", False) == index["retrieve"]
            and result["linked"]["oracle"] == index["oracle"]
            and result["linked"]["head_off"]
            == bool(index["head_off_requested"] and entry["checkpoint"]["copy_dim"]),
            "changed scoring flags",
        )
        recompute(result, private, data=data)
        output.append((result, private))
    return output


def _difference(left, right):
    """Matched document draws within task and language, all 16 queries per document."""
    group = {}
    for a, b in zip(left, right, strict=True):
        check(
            all(a[k] == b[k] for k in ("task", "domain", "id", "fingerprint")), "unpaired document"
        )
        key = a["domain"], a["task"]
        values = []
        for x, y in zip(a["answers"], b["answers"], strict=True):
            check(all(x[k] == y[k] for k in ("query", "tokens", "pages")), "unpaired query")

            def metric(r):
                p = r["pages"]
                return np.array(
                    [
                        r["candidate"] == p,
                        r["shortlist"] == p,
                        r["selected"] == p,
                        r["first_required"],
                        r["reply_first"] or 0,
                        r["learned"]["exact"],
                        r["learned"]["causal_nll"] * r["tokens"],
                    ],
                    dtype=float,
                )

            values.append(
                (
                    metric(x) - metric(y),
                    np.array([1, 1, 1, 1, int(a["task"] != "math"), 1, x["tokens"]]),
                )
            )
        group.setdefault(key, []).append(np.asarray(values).sum(0))
    check(len(group) == 8 and all(len(g) == 4 for g in group.values()), "resampling strata")
    summary = np.array([group[k] for k in sorted(group)])
    ix = np.random.default_rng(42).integers(0, 4, size=(8, 10000, 4))
    names = (
        "all_candidate",
        "all_shortlist",
        "all_selected",
        "first_required",
        "reply_first",
        "exact",
        "causal_nll",
    )
    estimates = {}
    for i, name in enumerate(names):
        a, b = summary[..., i].sum((0, 1))
        draws = summary[..., i][np.arange(8)[:, None, None], ix].sum((0, 2))
        bounds = np.quantile(draws[:, 0] / draws[:, 1], (0.025, 0.975)).tolist()
        estimates[name] = dict(estimate=float(a / b), ci95=bounds)
    return estimates


def matched(runs):
    """Compare three pinned development runs. Distinct training designs remain confounded."""
    table = {r["checkpoint"]["retrieval"]: (r, p) for r, p in runs}
    check(
        len(runs) == len(table) and set(table) == set(audit.BUDGET),
        "require exhaustive, indexed and lexical exactly once",
    )
    first, private = table["exhaustive"]
    check(len({r["checkpoint"]["sha256"] for r, p in runs}) == len(runs), "checkpoint reuse")
    for result, other in runs:
        check(
            all(
                result["checkpoint"][k] == first["checkpoint"][k]
                for k in ("seed", "positions", "step", "observer")
            )
            and all(result[k] == first[k] for k in ("precision", "world"))
            and all(
                result["linked"][k] == first["linked"][k]
                for k in ("bindings", "protocol", "panel", "tokenizer", "oracle")
            )
            and result.get("posthoc", {}).get("bindings")
            == first.get("posthoc", {}).get("bindings")
            and ("language" in result) == ("language" in first),
            "unmatched development panels",
        )
        for k in ("trials", "language"):
            check(
                [(x["domain"], x["id"], x["source"]) for x in private.get(k, ())]
                == [(x["domain"], x["id"], x["source"]) for x in other.get(k, ())],
                "different primary prompts",
            )
    return dict(
        split="development",
        protocol=audit.VERSION,
        draws=10000,
        exploratory=True,
        records={name: r for name, (r, p) in table.items()},
        paired={
            a + "_minus_" + b: _difference(table[a][1]["linked"], table[b][1]["linked"])
            for a, b in (
                ("indexed", "exhaustive"),
                ("lexical", "exhaustive"),
                ("lexical", "indexed"),
            )
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", nargs=2, metavar=("OUT", "COMPLETE_SHA256"), action="append", required=True
    )
    parser.add_argument("--data", type=Path, help="optional development input digest replay")
    parser.add_argument("--matched", type=Path, help="fresh private 3-router review path")
    args = parser.parse_args()
    runs = []
    for directory, digest in args.run:
        runs.extend(readback(Path(directory), digest, data=args.data))
    if args.matched:
        check(not args.matched.exists(), "fresh review path required")
        result = matched(runs)
        save(args.matched, result)
        check(read(args.matched) == result, "review write mismatch")
    print(
        json.dumps(
            dict(
                verified=len(runs),
                matched=bool(args.matched),
                observer=audit.observer_id(),
                replay=sha(Path(__file__)),
            )
        )
    )


if __name__ == "__main__":
    main()
