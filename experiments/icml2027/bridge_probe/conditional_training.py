"""Exploratory rank protection. Only the original three pinned training packets are eligible."""

import argparse
import json
from collections import Counter
from pathlib import Path

from . import training as source
from .conditional import ConditionalIndex, METHODS
from .index import PAGE


def score(task, support, choice):
    """Evaluate four complete ordered pairs. Labels enter only after selection."""
    required = set(support[-1:] if task == "update" else support)
    stats = Counter(
        queries=1,
        posting_slots=choice.posting_slots,
        frequency_reads=choice.count_reads,
        staged_pages=choice.staged_pages,
    )
    hits = {}
    for name in METHODS:
        pair = getattr(choice, name)
        hits[name] = required <= set(pair)
        stats[name + "_all_required_top2"] = int(hits[name])
        stats[name + "_all_evidence_top2"] = int(set(support) <= set(pair))
        stats[name + "_any_required_first"] = int(pair[0] in required)
        for role, location in zip(source._ROLES[task], support, strict=True):
            stats[name + "_" + role + "_first"] = int(location == pair[0])
            stats[name + "_" + role + "_second"] = int(location == pair[1])
            stats[name + "_" + role + "_missing"] = int(location not in pair)
        if name != "lexical":
            stats[name + "_gain"] = int(hits[name] and not hits["lexical"])
            stats[name + "_loss"] = int(hits["lexical"] and not hits[name])
            stats[name + "_new_first"] = int(pair[0] != choice.lexical[0])
            stats[name + "_new_pair"] = int(set(pair) != set(choice.lexical))
    # Hypothetical perfect decisions between complete candidate pairs. Do
    # not give the selector access to these support labels or these bounds.
    can_preserve = choice.lexical[0] in choice.bridge
    stats["either_pair"] = int(hits["lexical"] or hits["bridge"])
    stats["either_preserving_first"] = int(hits["lexical"] or (can_preserve and hits["bridge"]))
    stats["first_available_in_bridge"] = int(can_preserve)
    stats["chain_beats_corroboration"] = int(choice.signals.chain > choice.signals.corroborated)
    source._check(not stats["protected_new_first"])
    source._check(hits["protected"] <= stats["either_preserving_first"] <= stats["either_pair"])
    source._check(hits["permissive"] <= stats["either_pair"])
    return stats


def _packet(rows, tokens, tags):
    result = source._empty()
    for i, row in enumerate(rows):
        if row["task"] == "plain":
            source._check(not row["answers"])
            continue
        index = ConditionalIndex()
        prev = 0
        for j, (cut, support) in enumerate(source._labels(row, tags)):
            new = tokens[i, prev:cut]
            source._check(new.size == cut - prev and int(new.max()) < 248070)
            # Both code paths see only the newly committed token IDs.
            route = index.extend(new).compare_routes()
            source._check(
                route.posting_slots <= 124 and route.count_reads <= 30 and route.staged_pages <= 128
            )
            for name in METHODS:
                pair = getattr(route, name)
                source._check(
                    len(set(pair)) == 2 and min(pair) >= 0 and max(pair) < cut // PAGE - 1
                )
            metrics = score(row["task"], support, route)
            result["all_queries"][row["task"]].update(metrics)
            if not j:
                result["first_query"][row["task"]].update(metrics)
            prev = cut
    if tags is not None:
        source._check(not tags)
    return result


def replay(training_root):
    root = source._root(training_root)
    manifests = [source._manifest(root, part, digest) for part, _, digest in source._RELEASES]
    labels = source._verified(root.parent / "hl-next16/raw/links.jsonl", source._LINKS)
    tags = {row["slot"]: row for row in map(json.loads, labels.splitlines())}
    source._check(len(labels.splitlines()) == len(tags) == source._LINKED)
    output = {}
    pooled = source._empty()
    for (part, cohort, _), release in zip(source._RELEASES, manifests, strict=True):
        path = root / part
        rows = json.loads(source._verified(path / "rows.json", release["rows"]))
        source._check(
            len(rows) == source._ROWS and Counter(row["task"] for row in rows) == release["tasks"]
        )
        data = source._tokens(path / "tokens.u32", release["tokens"])
        counts = _packet(rows, data, tags if cohort == "screen" else None)
        del data
        for scope, sub in counts.items():
            for task, values in sub.items():
                expected = release["tasks"][task] * (
                    1 if scope == "first_query" else source._QUERIES
                )
                source._check(values["queries"] == expected)
                pooled[scope][task].update(values)
        output[cohort] = counts
    return dict(
        training_only=output,
        pooled=pooled,
        design=dict(
            exploratory=1,
            fitted_parameters=0,
            protected_primary=1,
            static_state_bytes_per_row=10 * (1 << 20),
            posting_slot_limit=124,
            count_read_limit=30,
            staged_historical_page_limit=128,
            gate_ngram_equalities=6 * 14 * 14 + 15 * 15,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--training-root", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = replay(args.training_root)
    except (ValueError, KeyError, TypeError, IndexError, OSError, RuntimeError, OverflowError):
        parser.exit(
            2, "Conditional replay rejected the input. Verify the original training release.\n"
        )
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
