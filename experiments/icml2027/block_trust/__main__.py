"""Regrade authorized development losses. Published results contain only aggregates."""

import argparse
import json
from pathlib import Path

from contiguous_gate import effects
from data import sha
from target_support import by_hash as parent, decide

from . import check, summary

HERE = Path(__file__).parent


def local_rule(tokens, row):
    """Select saved interventions before attaching any values to their outcomes."""
    policy = []
    for cut in range(16128, 16384, 32):
        prefix = tokens[:cut]
        pair, local = decide(prefix, 12288)
        recent = tuple(prefix[-16:].tolist())
        grams = {recent[i : i + 8] for i in range(9)}
        historical = [
            tuple(prefix[16 * p : 16 * p + 16].tolist()) for p in pair if p < 768
        ]
        small = any(recent[-4:] == x[j : j + 4] for x in historical for j in range(12))
        large = any(x[j : j + 8] in grams for x in historical for j in range(8))
        check((pair != local) == bool(historical), "local decision changed")
        policy.append((1 if small else 2 if historical else 0, large))
    check([g for g, _ in policy] == row["group"], "wrong visible group")
    result = effects.from_counterfactual(row)
    for j, (g, large) in enumerate(policy):
        if g == 2 and large:
            result["group"][j] = 1
            result["redirected"][j] = False
            for key in ("mean", "first"):
                result[key][j][2] = list(row[key][j][1])
    effects.validate(result)
    return result


def reconstructed(pilot, root, private, arm, expected):
    """At 2048 all three required counterfactuals were scored independently."""
    file = parent.EVIDENCE / (arm.lower() + "-2048.json")
    ref = parent.read(file)
    paired = parent.read(parent.EVIDENCE / "paired-2048.json", parent.PAIR)
    check(paired["checkpoints"][arm] == expected, "wrong 2048 checkpoint")
    rows = parent.source(root, arm, ref, paired)
    originals = parent.receipt(private, ref)
    check(parent.summary.describe(originals) == ref["groups"], "changed 2048 scores")
    documents = parent.match_documents(parent.documents(pilot), rows)
    result = [local_rule(x, r) for x, r in zip(documents, originals, strict=True)]
    return result, ref["receipt"], sha(file)


def direct(root, pilot, step, arm, expected, private, report, pin):
    """Use the authorized parent CLI to authenticate every row before reuse."""
    from cued_gate import development as gate

    prior = parent.read(report, pin)
    original = gate.run(
        root, pilot, step, arm, expected, private, prior["receipt"], True
    )
    check(original == prior and prior["measurement"] == "direct", "wrong check")
    rows, chain = gate.parent.snapshot(private, prior["receipt"], True)
    check(chain.hexdigest() == prior["receipt"], "record set changed")
    values = []
    for i, entry in enumerate(rows[1:]):
        check(entry["ordinal"] == i, "wrong ordinal")
        gate.verify(entry["data"])
        values.append(entry["data"]["cued"])
    return values, prior["receipt"], pin


def run(pilot, root, private, arm, step, expected, report=None, pin=None):
    check(arm in ("F1", "F2") and step in (2048, 6144, 8834), "wrong phase")
    if step == 2048:
        check(report is None and pin is None, "fixed parent required")
        rows, receipt, reference = reconstructed(pilot, root, private, arm, expected)
        kind = "verified-address-interventions"
    else:
        check(report is not None and pin is not None, "direct references required")
        rows, receipt, reference = direct(
            root, pilot, step, arm, expected, private, report, pin
        )
        kind = "verified-direct-gates"
    values = summary([x["first"] for x in rows], [x["mean"] for x in rows])
    return dict(
        step=step,
        arm=arm,
        split="development",
        source=kind,
        checkpoint=expected,
        receipt=receipt,
        parent_report=reference,
        redirected=sum(sum(x["redirected"]) for x in rows),
        implementation=parent.digest(
            [
                sha(p)
                for p in (
                    HERE / "DESIGN.md",
                    HERE / "__init__.py",
                    __file__,
                    parent.__file__,
                    effects.__file__,
                    HERE.parent / "target_support/__init__.py",
                    parent.control.__file__,
                    parent.index.__file__,
                )
            ]
        ),
        estimand="equal-prior-block-posterior",
        results=values,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for flag in ("pilot", "root", "private"):
        cli.add_argument("--" + flag, required=True, type=Path)
    cli.add_argument("--arm", required=True, choices=("F1", "F2"))
    cli.add_argument("--step", required=True, type=int, choices=(2048, 6144, 8834))
    cli.add_argument("--expected", required=True)
    cli.add_argument("--report", type=Path)
    cli.add_argument("--pin")
    print(
        json.dumps(
            run(**vars(cli.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
