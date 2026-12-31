"""Audit selected page support. No model, answer scoring, or individual results.

short_only is the four-token suffix rule. cued adds the eight-token rule.
An eligible query contains at least one remote native address. A paired
gain means the right-hand method acquired all required pages when the
left-hand method missed at least one. Removed controls have no support
label and contribute only to decision and address counts.
"""

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from bridge_probe.control import lexical
from contiguous_gate.coverage import decide as short_only
from cycle_four import layout
from data import check
from evaluation import linked
from evaluation.long_context import digest
from revision_order import routes

from . import VERSION

METHODS = ("lexical", "short_only", "cued")
ROLES = {
    "span": ("reply",),
    "related": ("anchor", "reply"),
    "math": ("operand_one", "operand_two"),
    "update": ("stale", "latest"),
    "intact": ("reply",),
    "removed": (),
    "updated": ("stale", "latest"),
    "unrelated": ("reply",),
}


def _oracle(prefix):
    """Scalar checks on a single visible prefix. No suffix lookup implementation reused."""
    floor = max(0, 16 * (len(prefix) // 256) - 240)
    native = lexical(prefix)
    local = tuple(floor + p for p in lexical(prefix[16 * floor :]))
    far = [p for p in native if p < floor]
    query = tuple(prefix[-16:])
    cues = {query[i : i + 8] for i in range(9)}
    suffix = longer = 0
    for p in far:
        page = tuple(prefix[16 * p : 16 * (p + 1)])
        suffix += int(any(page[j : j + 4] == query[-4:] for j in range(12)))
        longer += int(any(page[j : j + 8] in cues for j in range(8)))
    return native, local, len(far), suffix, longer


def _checked(prefix, cued):
    """Run both gates on only the visible IDs, checking both ordered pairs at every cut."""
    check(prefix.ndim == 1 and len(prefix) % 32 == 0, "unaligned prefix")
    native, local, remote, suffix, longer = _oracle(prefix)
    pairs = {"lexical": native}
    for name, decide in (("short_only", short_only), ("cued", cued)):
        # A fresh copy per method excludes any influence from uncommitted tokens.
        x = torch.from_numpy(prefix.astype(np.int32)).reshape(1, -1, 16)
        info = {}
        trained, chosen = decide(x, torch.tensor([x.size(1)]), info)
        match = bool(suffix or (name == "cued" and longer))
        redirect = bool(remote) and not match
        expected = local if redirect else native
        check(
            trained.tolist() == [[list(native)]]
            and chosen.tolist() == [[list(expected)]]
            and info["local_pair"].tolist() == [[list(local)]]
            and info["remote_match"].tolist() == [[match]]
            and info["redirected"].tolist() == [[redirect]],
            "ordered lookup or gate disagrees with prefix oracle",
        )
        if name == "cued":
            check(
                info["suffix_match"].tolist() == [[bool(suffix)]]
                and info["long_match"].tolist() == [[bool(longer)]]
                and info["native_pair"].tolist() == trained.tolist(),
                "incorrect cued decomposition",
            )
        pairs[name] = tuple(chosen[0, 0].tolist())
    return pairs, remote, suffix, longer


def _counts(task, support, decision):
    """Only this function sees task semantics and labeled support positions."""
    pairs, remote, suffix, longer = decision
    roles = ROLES[task]
    check(len(roles) == len(set(support)) == len(support), "invalid support")
    required = set(support[-1:] if task in ("updated", "update") else support)
    row = Counter(
        queries=1,
        labeled=int(bool(required)),
        reference_checked=1,
        eligible=int(remote > 0),
        eligible_addresses=remote,
        suffix_matched=int(suffix > 0),
        longer_matched=int(longer > 0),
        longer_only=int(longer > 0 and not suffix),
    )
    complete = {}
    for name, pair in pairs.items():
        row[name + "_newer_first"] = int(pair[0] > pair[1])
        row[name + "_older_first"] = int(pair[0] < pair[1])
        if not required:
            continue
        complete[name] = required <= set(pair)
        row[name + "_all_required_top2"] = int(complete[name])
        row[name + "_required_first"] = int(pair[0] in required)
        row[name + "_required_second"] = int(pair[1] in required)
        for role, p in zip(roles, support, strict=True):
            row[f"{name}_{role}_first"] = int(p == pair[0])
            row[f"{name}_{role}_second"] = int(p == pair[1])
        if len(roles) == 2:
            row[name + "_both_records"] = int(set(support) == set(pair))
            row[f"{name}_{roles[0]}_then_{roles[1]}"] = int(pair == support)
            row[f"{name}_{roles[1]}_then_{roles[0]}"] = int(pair == support[::-1])
    for left, right in combinations(METHODS, 2):
        key = left + "_to_" + right
        a, b = pairs[left], pairs[right]
        row[key + "_changed"] = int(a != b)
        row[key + "_changed_addresses"] = sum(i != j for i, j in zip(a, b, strict=True))
        row[key + "_changed_set"] = int(set(a) != set(b))
        row[key + "_reordered_only"] = int(a == b[::-1])
        if required:
            row[key + "_gains"] = int(not complete[left] and complete[right])
            row[key + "_losses"] = int(complete[left] and not complete[right])
    return row


def _validate(groups, count):
    for task, row in groups.items():
        labeled = count if task != "removed" else 0
        check(
            row["queries"] == row["reference_checked"] == count and row["labeled"] == labeled,
            "incomplete task coverage",
        )
        for left, right in combinations(METHODS, 2):
            key = left + "_to_" + right
            check(
                row[key + "_changed"] == row[key + "_changed_set"] + row[key + "_reordered_only"]
                and row[key + "_changed"] <= row["eligible"]
                and row[key + "_gains"] + row[key + "_losses"] <= row[key + "_changed"]
                and row[right + "_all_required_top2"] - row[left + "_all_required_top2"]
                == row[key + "_gains"] - row[key + "_losses"],
                "inconsistent paired counts",
            )
        check(row["short_only_to_cued_changed"] == row["longer_only"], "unexpected gate change")


def evaluate(pilot, *, cued=None):
    """Require both frozen development populations before any lookup."""
    if cued is None:
        from cued_gate.coverage import decide as cued

    documents = list(linked.documents(pilot, 0, 1))
    identities = [meta for meta, _, _ in documents]
    check(
        [(linked.LANGUAGES.index(m["domain"]), m["id"], m["task"]) for m in identities]
        == linked._inventory()
        and linked._commitment(identities) == linked.BINDINGS
        and all(
            x.shape == (16384,)
            and len(ann) == 16
            and linked._fingerprint(x, ann) == m["fingerprint"]
            for m, x, ann in documents
        ),
        "linked commitment mismatch",
    )
    check(layout.commitment(pilot, True) == routes.PANEL, "direct commitment mismatch")
    tasks = {task: Counter() for task in linked.TASKS}
    bindings = {condition: Counter() for condition in routes.CONDITIONS}
    proof = []
    for meta, x, annotations in documents:
        for ann in annotations:
            cut = ann["answer"][0]
            decision = _checked(x[:cut], cued)
            proof.append((meta["domain"], meta["id"], cut, decision))
            support = tuple(p // 16 for p in ann["evidence"])
            tasks[meta["task"]].update(_counts(meta["task"], support, decision))

    order = [(d, i) for d in linked.LANGUAGES for i in range(20)]
    trial_rows = routes.trials(layout._documents(pilot))
    for expected, (domain, i, x, _, pos) in zip(order, trial_rows, strict=True):
        check(
            (domain, i) == expected
            and x.shape == (4, 16352)
            and pos == layout._position(layout._ordinal(linked.LANGUAGES.index(domain), i)),
            "direct control order or placement changed",
        )
        decisions = [_checked(prefix, cued) for prefix in x]
        proof.append((domain, i, decisions))
        # Direct probes write the unrelated key 256 tokens before the end,
        # then the updated binding 128 tokens before the end. Removed has no target.
        cut = x.shape[1]
        supports = {
            "intact": (pos // 16,),
            "removed": (),
            "updated": (pos // 16, (cut - 128) // 16),
            "unrelated": ((cut - 256) // 16,),
        }
        for name, decision in zip(routes.CONDITIONS, decisions, strict=True):
            bindings[name].update(_counts(name, supports[name], decision))

    _validate(tasks, 128)
    _validate(bindings, 40)
    return dict(
        version=VERSION,
        split="development",
        bindings=bindings,
        linked=tasks,
        linked_commitment=linked.BINDINGS,
        panel=routes.PANEL,
        decision_digest=digest(proof),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pilot", type=Path, required=True)
    torch.set_num_threads(1)
    print(json.dumps(evaluate(cli.parse_args().pilot), sort_keys=True, indent=2, allow_nan=False))
