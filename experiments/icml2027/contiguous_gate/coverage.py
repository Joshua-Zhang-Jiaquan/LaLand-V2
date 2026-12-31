"""Training-only retrieval coverage for the native and contiguous lexical policies.

Run with --training-root pointing to the directory of the three pinned
packets. The sole public output is aggregate JSON. No LM or labels are
consulted by decide(). This sparse audit measures coverage only.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from architecture import lexical
from architecture.archive import Pages
from bridge_probe import training as frozen
from bridge_probe.control import lexical as oracle
from confirmation_training.binding import bind
from one_index import training as base
from one_index.lookup import History

from . import VERSION
from .lookup import _Reads, _gate


_STRIDE = 32


@torch.no_grad()
def decide(x, pos, diagnostics=None):
    """Score only the requested cuts, using the deployed rank and gate.

    History's exclusive predecessor bound is the visible query page, even
    when clean future pages share the same sorted segment. Query starts
    are absolute page counts. A coverage query needs two historical pages.
    """
    frozen._check(
        x.device.type == pos.device.type == "cpu"
        and x.dtype == torch.int32
        and x.ndim == 3
        and x.size(0) > 0
        and x.size(2) == 16
        and x.size(1) <= lexical.MAX_PAGES
        and ((x >= 0) & (x < 248070)).all()
        and pos.dtype == torch.long
        and pos.ndim == 1
        and len(pos) > 0
        and (pos[1:] > pos[:-1]).all()
        and ((pos >= 4) & (pos % 2 == 0) & (pos <= x.size(1))).all()
        and pos[-1] + 2 <= lexical.MAX_PAGES
    )
    reads = _Reads(Pages((x,)))
    query = reads.fetch((pos - 1)[None, :, None].expand(len(x), -1, -1)).squeeze(2).int()
    raw = History(x, 0, None).read(lexical._buckets(query), pos, 2)
    native = lexical._rerank(query, raw, reads, pos)
    # Early cuts have a zero floor and cannot trigger a redirection.
    final, local, match, redirect = _gate(reads, native, pos, 0)
    if diagnostics is not None:
        diagnostics.update(local_pair=local, remote_match=match, redirected=redirect)
    return native[..., :2], final[..., :2]


def _reference(prefix):
    """Independent NumPy reconstruction using only a committed, flat prefix."""
    first = max(0, 16 * (prefix.size // 256) - 240)
    native = oracle(prefix)
    local = tuple(p + first for p in oracle(prefix[16 * first :]))
    far = [p for p in native if p < first]
    match = any(
        np.array_equal(prefix[i : i + 4], prefix[-4:])
        for p in far
        for i in range(16 * p, 16 * p + 12)
    )
    redirect = bool(far) and not match
    return native, local if redirect else native, local, match, redirect


def _record(task, support, cut, native, final, local, match, redirect, checked):
    """Score the frozen pairs. Only the current reply is required on updates.

    lexical_only counts complete-support losses and conditional_only gains.
    The role fields distinguish first/second positions. For both methods,
    complete_with_required_first / any_required_first is conditional support.
    """
    first = max(0, 16 * (cut // 256) - 240)
    distant = sum(p < first for p in native)
    frozen._check(
        all(
            len(set(pair)) == 2 and 0 <= min(pair) and max(pair) < cut // 16 - 1
            for pair in (native, final, local)
        )
        and min(local) >= first
        and (distant or native == local)
        and (distant or not match)
        and redirect == (bool(distant) and not match)
        and final == (local if redirect else native)
    )
    r = Counter(
        {
            k.replace("bridge", "conditional"): v
            for k, v in frozen._record(task, support, native, final).items()
        }
    )
    required = set(support[-1:] if task == "update" else support)
    for name, pair in (("lexical", native), ("conditional", final)):
        r[name + "_any_required_second"] = int(pair[1] in required)
        r[name + "_complete_with_required_first"] = int(
            pair[0] in required and required <= set(pair)
        )
    a, b = native[0] != final[0], native[1] != final[1]
    r.update(
        changed=int(a or b),
        changed_primary=int(a),
        changed_secondary=int(b),
        changed_both=int(a and b),
        local_only=int(not distant),
        kept_distant=int(match),
        redirected=int(redirect),
        native_distant_pages=distant,
        kept_distant_pages=distant * int(match),
        reference_checked=int(checked),
    )
    return r


def measure(rows, tokens, tags=None, *, size=8):
    """Freeze both ordered pairs per batch before looking at support labels.

    Check every cut on linked documents 0, 32, 64, ... within each packet.
    Selection is independent of tasks, retrieval, labels and batch size.
    """
    outcome = base.totals()
    linked = [i for i, row in enumerate(rows) if row["task"] != "plain"]
    frozen._check(len(linked) == frozen._LINKED and type(size) is int and size > 0)
    for start in range(0, len(linked), size):
        indices = linked[start : start + size]
        coords = {tuple(a for a, _ in rows[i]["answers"]) for i in indices}
        frozen._check(len(coords) == 1)
        cuts = next(iter(coords))
        pos = torch.tensor(cuts, dtype=torch.long) // 16
        pages = torch.from_numpy(tokens[indices].astype("int32")).view(len(indices), -1, 16)
        info = {}
        native, gated = decide(pages, pos, info)
        pairs = torch.stack((native, gated, info["local_pair"]), dim=2).tolist()
        flags = torch.stack((info["remote_match"], info["redirected"]), dim=-1).tolist()
        for k, (i, ordered, events) in enumerate(zip(indices, pairs, flags, strict=True)):
            row = rows[i]
            checked = (start + k) % _STRIDE == 0
            labels = frozen._labels(row, tags)
            for j, ((cut, support), addresses, event) in enumerate(
                zip(labels, ordered, events, strict=True)
            ):
                frozen._check(cut == cuts[j])
                observed = (*map(tuple, addresses), *event)
                if checked:
                    frozen._check(observed == _reference(tokens[i, :cut]))
                value = _record(row["task"], support, cut, *observed, checked)
                outcome["all_queries"][row["task"]].update(value)
                if j == 0:
                    outcome["first_query"][row["task"]].update(value)
    frozen._check(not tags)
    return outcome


def verify(observed, baseline):
    """Require every native marginal to reproduce the frozen training report."""
    base.verify(observed, baseline)
    for rows in observed.values():
        for task, r in rows.items():
            frozen._check(
                r["queries"] == r["local_only"] + r["kept_distant"] + r["redirected"]
                and r["changed"] == r["redirected"] == r["changed_set"]
                and r["changed"]
                == r["changed_primary"] + r["changed_secondary"] - r["changed_both"]
                and r["reordered_only"] == 0
                and r["lexical_only"] + r["conditional_only"] <= r["changed"]
                and r["kept_distant"] <= r["kept_distant_pages"] <= 2 * r["kept_distant"]
                and r["redirected"]
                <= r["native_distant_pages"] - r["kept_distant_pages"]
                <= 2 * r["redirected"]
            )
            for method in ("lexical", "conditional"):
                for role in frozen._ROLES[task]:
                    frozen._check(
                        sum(r[f"{method}_{role}_{k}"] for k in ("first", "second", "missing"))
                        == r["queries"]
                    )


# Preserve the audited path restrictions, three exact release pins, screen
# annotation digest, packet hashes and per-packet native verification.
_replay = bind(base.run, measure=measure, verify=verify)


def _totals(scopes, packet_count):
    for scope, tasks in scopes.items():
        # Only quantities with a common denominator belong to the total.
        # Role-specific counts remain in their respective task slices.
        keys = set.intersection(*(set(r) for r in tasks.values()))
        total = {k: sum(r[k] for r in tasks.values()) for k in keys}
        queries = 1 if scope == "first_query" else frozen._QUERIES
        frozen._check(
            total["queries"] == packet_count * frozen._LINKED * queries
            and total["reference_checked"]
            == packet_count * len(range(0, frozen._LINKED, _STRIDE)) * queries
        )
        tasks["total"] = total


def run(root):
    """Return aggregate counts for the three verified training cohorts only."""
    result = _replay(root)
    packets = result["training_only"]
    frozen._check(set(packets) == {"screen", "early", "late"})
    for scope in packets.values():
        _totals(scope, 1)
    _totals(result["pooled"], len(packets))
    return dict(split="training", policy=VERSION, reference_stride=_STRIDE, **result)


def synthetic_geometry():
    """Isolate the effect of trailing prompt tokens on dual-record access.

    Three generated 16K prefixes have the same two distant records per
    query and eight-token key. The prompt ends with that key or appends
    one or two symbols absent from either record. This is a structural
    control with invented IDs, independent of any tokenizer or packet.
    It never contributes to the training report.
    """
    x = np.tile(np.arange(16384, dtype=np.int32), (3, 1))
    cuts = [14432 + j * 128 for j in range(16)]
    supports = []
    for j, cut in enumerate(cuts):
        a, b = (2 + j) * 128, (40 + j) * 128
        supports.append((a // 16, b // 16))
        key = x[0, a : a + 8].copy()
        x[:, b : b + 8] = key
        for k in range(3):
            x[k, cut - k - 8 : cut - k] = key
            x[k, cut - k : cut] = np.arange(240000, 240000 + k)
    info = {}
    pages = torch.from_numpy(x).reshape(3, -1, 16)
    native, final = decide(pages, torch.tensor(cuts) // 16, info)
    pairs = torch.stack((native, final, info["local_pair"]), 2).tolist()
    counts = {}
    for k in range(3):
        r = Counter()
        for j, cut in enumerate(cuts):
            observed = (
                *map(tuple, pairs[k][j]),
                info["remote_match"][k, j].item(),
                info["redirected"][k, j].item(),
            )
            frozen._check(observed == _reference(x[k, :cut]))
            r.update(_record("math", supports[j], cut, *observed, True))
        counts[f"trailing_{k}"] = r
    return dict(split="synthetic", policy=VERSION, counts=counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--training-root", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        result = run(args.training_root)
    except (ValueError, KeyError, TypeError, OSError, IndexError, RuntimeError, OverflowError):
        parser.exit(2, "Training coverage rejected. Verify the original training release.\n")
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
