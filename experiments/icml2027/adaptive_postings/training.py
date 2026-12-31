"""Matched selectors at sparse training cuts. Native shadow reads are diagnostic work."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from architecture import lexical
from architecture.archive import Pages
from bridge_probe import training as frozen
from confirmation_training.binding import bind
from one_index import training as base
from one_index.lookup import History

from . import VERSION
from .lookup import rerank


@torch.no_grad()
def decide(x, pos, diagnostics=None):
    """Return native, provisional and final ordered pairs for each [batch, cut]."""
    frozen._check(
        x.ndim == 3
        and x.dtype == torch.int32
        and x.size(2) == 16
        and 0 < x.size(1) <= lexical.MAX_PAGES
        and ((x >= 0) & (x < 248070)).all()
        and pos.ndim == 1
        and pos.dtype == torch.long
        and pos.device == x.device
        and len(pos) > 0
        and bool(((pos > 0) & (pos % 2 == 0) & (pos <= x.size(1))).all())
    )
    table = History(x, 0, None)
    ids = Pages((x,))
    query = x.index_select(1, pos - 1)
    raw = table.read(lexical._buckets(query), pos, 2)
    native = lexical._rerank(query, raw, ids, pos)
    info = {}
    final = rerank(table, ids, query, pos, info)
    frozen._check(bool((info["attempted"] | (native == final).all(-1)).all()))
    if diagnostics is not None:
        diagnostics.update(info)
    return native[..., :2], info["first_pass"], final[..., :2]


def classify(native, direct, final, attempted, redirected):
    """Attribute an ordered-pair change to the branch that actually ran."""
    phase = "redirected" if redirected else "failed" if attempted else "bypassed"
    frozen._check(
        (not redirected or attempted)
        and (direct[0] == final[0] if attempted else native == final)
        and redirected == (attempted and direct != final)
    )
    changed = native != final
    reordered = changed and native == final[::-1]
    counts = Counter(
        attempted=int(attempted),
        bypassed=int(not attempted),
        failed=int(attempted and not redirected),
        redirected=int(redirected),
        direct46_changed=int(native != direct),
        direct46_changed_primary=int(native[0] != direct[0]),
        restored=int(not attempted and native != direct),
        changed=int(changed),
        changed_primary=int(native[0] != final[0]),
    )
    for name in ("bypassed", "failed", "redirected"):
        counts[name + "_changed"] = int(phase == name and changed)
        counts[name + "_changed_set"] = int(phase == name and changed and not reordered)
        counts[name + "_reordered_only"] = int(phase == name and reordered)
    return counts


def _record(task, support, native, direct, final, attempted, redirected):
    # Keep the old lexical/conditional contingency table for the pinned verifier.
    # Give the other two paired contrasts their own unambiguous names.
    result = Counter(
        {
            k.replace("bridge", "conditional"): v
            for k, v in frozen._record(task, support, native, final).items()
        }
    )
    reduced = frozen._record(task, support, native, direct)
    result.update(
        {
            k.replace("bridge", "direct46"): v
            for k, v in reduced.items()
            if k.startswith("bridge_") and k != "bridge_only"
        }
    )
    onward = frozen._record(task, support, direct, final)
    result.update(
        native_over_direct=reduced["lexical_only"],
        direct_over_native=reduced["bridge_only"],
        direct_over_final=onward["lexical_only"],
        final_over_direct=onward["bridge_only"],
    )
    result.update(classify(native, direct, final, attempted, redirected))
    return result


def measure(rows, tokens, tags=None, *, size=8):
    outcome = base.totals()
    work = [i for i, r in enumerate(rows) if r["task"] != "plain"]
    frozen._check(len(work) == frozen._LINKED and type(size) is int and size > 0)
    for start in range(0, len(work), size):
        indices = work[start : start + size]
        coords = {tuple(a for a, _ in rows[i]["answers"]) for i in indices}
        frozen._check(len(coords) == 1)
        cuts = next(iter(coords))
        pos = torch.tensor(cuts, dtype=torch.long) // 16
        pages = torch.from_numpy(tokens[indices].astype("int32")).view(len(indices), -1, 16)
        info = {}
        pairs = torch.stack(decide(pages, pos, info), dim=2).tolist()
        flags = torch.stack([info["attempted"], info["redirected"]], dim=-1).tolist()
        for i, records, phases in zip(indices, pairs, flags, strict=True):
            row = rows[i]
            task = row["task"]
            # Evidence is accessed only after selecting every pair in the batch.
            labels = frozen._labels(row, tags)
            for j, ((a, support), groups, phase) in enumerate(
                zip(labels, records, phases, strict=True)
            ):
                frozen._check(
                    a == cuts[j]
                    and all(
                        len(set(p)) == 2 and 0 <= min(p) <= max(p) < a // 16 - 1 for p in groups
                    )
                )
                record = _record(task, support, *map(tuple, groups), *phase)
                outcome["all_queries"][task].update(record)
                if not j:
                    outcome["first_query"][task].update(record)
    frozen._check(not tags)
    return outcome


def verify(observed, baseline):
    base.verify(observed, baseline)
    for tasks in observed.values():
        for r in tasks.values():
            frozen._check(
                r["queries"] == r["attempted"] + r["bypassed"]
                and r["attempted"] == r["redirected"] + r["failed"]
                and r["bypassed_changed"] == 0
                and r["changed"] == r["failed_changed"] + r["redirected_changed"]
                and r["changed"] == r["changed_set"] + r["reordered_only"]
                and r["changed_set"] == r["failed_changed_set"] + r["redirected_changed_set"]
                and r["reordered_only"]
                == r["failed_reordered_only"] + r["redirected_reordered_only"]
                and r["direct46_all_required_top2"]
                == r["lexical_all_required_top2"]
                + r["direct_over_native"]
                - r["native_over_direct"]
                == r["conditional_all_required_top2"]
                + r["direct_over_final"]
                - r["final_over_direct"]
            )


# Preserve the frozen manifest, hashes, cohorts, path guards and pooling.
_replay = bind(base.run, measure=measure, verify=verify)


def run(root):
    return dict(policy=VERSION, **_replay(root))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--training-root", type=Path, required=True)
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(parser.parse_args().training_root), sort_keys=True, indent=2, allow_nan=False
        )
    )
