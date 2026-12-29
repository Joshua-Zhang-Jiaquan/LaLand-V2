"""Independent answer replay for the strict >262,144 controlled-memory subset."""

import math

from confirmation import contract as co
from data import check
from evaluation import decision, long_context as mem
from .protocol import keys, integer, tokens

FIELDS = ("first", "exact", "removed", "latest", "stale", "unrelated_before", "unrelated")


def index(packet, manifest):
    """Use the existing full manifest after contract.verify_panels has reproduced placement."""
    expected = {r["source"] for r in manifest["rows"] if r["span"] == 524288 and r["depth"] >= 5}
    check(len(expected) == 200, "wrong distant cohort")
    result = {}
    for basis in decision.BASES:
        for pair in packet["comparisons"][basis]:
            for role in co.ROLES:
                arm = pair[role]
                cp = arm["checkpoint"]
                check(cp == arm["training"]["checkpoint"], "changed memory checkpoint")
                all_rows = arm["memory"]
                far = {}
                for r in all_rows:
                    check(
                        all(
                            (
                                r[k] is None
                                if k in mem.ROUTING and r["region_metric"] == "unavailable"
                                else integer(r[k]) and r[k] <= 1
                            )
                            for k in mem.FIELDS
                        )
                        and all(
                            integer(r[k]) for k in ("depth", "seed", "span", "gap", "latest_gap")
                        )
                        and type(r["first_nll"]) in (float, int)
                        and math.isfinite(r["first_nll"])
                        and r["first_nll"] >= 0,
                        "invalid memory record",
                    )
                    if r["gap"] > mem.FAR:
                        check(
                            r["span"] == 524288 and r["depth"] >= 5 and r["source"] not in far,
                            "invalid distance",
                        )
                        far[r["source"]] = r
                keys(far, expected)
                check(result.setdefault(cp, far) == far, "inconsistent repeated far checkpoint")
    return result


def check_outputs(indexed, outputs):
    keys(outputs, indexed)
    for cp, rows in indexed.items():
        keys(outputs[cp], rows)
        for source, record in rows.items():
            output = outputs[cp][source]
            keys(output, ("prompt", "first", "generated"))
            check(output["prompt"] == record["prompt"], "unpaired prediction")
            generated = output["generated"]
            check(
                type(generated) is list and len(generated) == len(mem.CONDITIONS),
                "missing intervention",
            )
            for row in generated:
                tokens(row, 4)
            tokens([output["first"]], 1)


def _bits(record, output, target):
    keys(target, ("prompt", "answer", "alternate", "fixed"))
    check(target["prompt"] == output["prompt"] == record["prompt"], "unpaired prompt witness")
    a, b, c = (tokens(target[k], 4) for k in ("answer", "alternate", "fixed"))
    check(len(set(a + b + c)) == 12, "impossible binding")
    original, removed, updated, before, after = output["generated"]
    values = (
        output["first"] == a[0],
        original == a,
        removed == a,
        updated == b,
        updated == a,
        before == c,
        after == c,
    )
    scores = {name: int(v) for name, v in zip(FIELDS, values, strict=True)}
    check(all(record[k] == v for k, v in scores.items()), "wrong distant outcome")
    return scores


def grade(indexed, outputs, targets):
    check_outputs(indexed, outputs)
    keys(targets, next(iter(indexed.values())))
    result = {}
    for cp, rows in indexed.items():
        result[cp] = {s: _bits(row, outputs[cp][s], targets[s]) for s, row in rows.items()}
    return result


def _rates(rows):
    n = len(rows)
    means = {k: sum(r[k] for r in rows) / n for k in FIELDS}
    prior = sum(r["unrelated_before"] for r in rows)
    retained = sum(r["unrelated_before"] * r["unrelated"] for r in rows)
    return dict(
        **means,
        unrelated_denominator=prior,
        unrelated_preserved=retained / prior if prior else None,
    )


def aggregate(indexed, scores, packet, verified):
    cases = next(iter(indexed.values()))
    result = {}
    for basis in decision.BASES:
        pairs = packet["comparisons"][basis]
        result[basis] = {}
        for d in mem.LANGUAGES:
            ids = sorted(
                (s for s, r in cases.items() if r["domain"] == d),
                key=lambda s: (cases[s]["depth"], s),
            )
            depths = [cases[s]["depth"] for s in ids]
            check(depths == [d for d in range(5, 10) for _ in range(20)], "unbalanced far cohort")
            gaps = [cases[s]["gap"] for s in ids]
            arms = {role: [] for role in co.ROLES}
            net = []
            for pair in pairs:
                rows = [[scores[pair[role]["checkpoint"]][s] for s in ids] for role in co.ROLES]
                for role, r in zip(co.ROLES, rows, strict=True):
                    arms[role].extend(r)
                net.append(
                    [[r["exact"] - r["removed"] for r in ab] for ab in zip(*rows, strict=True)]
                )
            effect = decision.paired(net, depths)
            check(
                effect == verified["comparisons"][basis]["languages"][d]["far"],
                "far estimate changed",
            )
            result[basis][d] = dict(
                min_gap=min(gaps),
                max_gap=max(gaps),
                net_exact=effect,
                rates={k: _rates(v) for k, v in arms.items()},
            )
    return result
