"""Replay only the three pinned 16K training packets. Print aggregate counts."""

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np

from .control import lexical
from .index import PAGE, PrefixIndex

# Exact release and screen annotation fingerprints from linked_audit.py.
# No caller-supplied filenames, checksums, split selectors or packet subsets.
_RELEASES = (
    ("screen", "screen", "2c98e65cd02fa7174fc21e00255d01bc30a4d43f99651aaffca6d3c1df68abf1"),
    ("part-00129", "early", "5538bdf4b2f9c67a06e788daee9c76e9c350e297dca41058a56fa943d09f3171"),
    ("part-04609", "late", "ff41e417993125caf9b18e3648097b00e6c3a29c0831df7e9936c3b514dad5cc"),
)
_LINKS = "ce5f40bada0c30243343b51031c2bed2377f432defb86e87526a76c39f6fb75d"
_TASKS = ("span", "update", "math", "related")
_ROLES = {
    "span": ("reply",),
    "update": ("stale", "reply"),
    "math": ("operand_one", "operand_two"),
    "related": ("anchor", "reply"),
}
_ROWS, _WIDTH, _LINKED, _QUERIES = 4096, 16384, 1024, 16
_FORBIDDEN = re.compile(
    r"(?:^|[-_.])(?:eval(?:uation)?|dev(?:elopment)?|test|holdout|held[-_]?out|confirm(?:ation)?|locked|blind|validation|benchmark|panel)(?:$|[-_.])",
    re.I,
)


def _check(ok):
    if not ok:
        raise ValueError("ineligible training packet")


def _root(path):
    root = Path(path).resolve(strict=True)
    _check(root.is_dir())
    _check(not any(_FORBIDDEN.search(p) for p in (*Path(path).parts, *root.parts)))
    return root


def _file(path):
    # Reject symlink redirection anywhere below the resolved training roots.
    _check(path.resolve(strict=True) == path and path.is_file())
    return path


def _verified(path, digest):
    value = _file(path).read_bytes()
    _check(hashlib.sha256(value).hexdigest() == digest)
    return value


def _manifest(root, part, digest):
    meta = json.loads(_verified(root / part / "release.json", digest))
    _check((meta["count"], meta["width"], meta["positions"]) == (_ROWS, _WIDTH, _ROWS * _WIDTH))
    _check(set(meta["tasks"]) == {"plain", *_TASKS})
    _check(meta["tasks"]["plain"] == _ROWS - _LINKED and sum(meta["tasks"].values()) == _ROWS)
    return meta


def _tokens(path, digest):
    with _file(path).open("rb") as f:
        _check(os.fstat(f.fileno()).st_size == _ROWS * _WIDTH * 4)
        _check(hashlib.file_digest(f, "sha256").hexdigest() == digest)
        f.seek(0)
        return np.memmap(f, dtype="<u4", mode="r", shape=(_ROWS, _WIDTH))


def _labels(row, tags):
    task = row["task"]
    _check(task in _TASKS)
    if tags is not None:
        tag = tags.pop(row["slot"])
        _check(tag["task"] == task)
        annotations = tag["links"]
        shift = 9
    else:
        annotations = row["annotations"]
        shift = 0
    _check(len(row["answers"]) == len(annotations) == _QUERIES)
    prev = 0
    for (a, b), ann in zip(row["answers"], annotations, strict=True):
        _check(type(a) is int and type(b) is int and prev < a < b <= _WIDTH and a % 32 == 0)
        _check(ann["answer"] == [a + shift, b + shift])
        pos = ann["evidence"]
        _check(len(pos) == len(_ROLES[task]) == len(set(pos)))
        _check(all(type(p) is int and p >= 0 and p % PAGE == 0 and p + PAGE < a for p in pos))
        yield a, tuple(p // PAGE for p in pos)
        prev = b


def _record(task, support, direct, bridge):
    """Only this scorer uses the role and evidence labels."""
    required = set(support[-1:] if task == "update" else support)
    stats = Counter(queries=1)
    ok = {}
    for name, pair in (("lexical", direct), ("bridge", bridge)):
        ok[name] = required <= set(pair)
        stats[name + "_all_required_top2"] = int(ok[name])
        stats[name + "_all_evidence_top2"] = int(set(support) <= set(pair))
        stats[name + "_any_required_first"] = int(pair[0] in required)
        for role, page in zip(_ROLES[task], support, strict=True):
            stats[name + "_" + role + "_first"] = int(page == pair[0])
            stats[name + "_" + role + "_second"] = int(page == pair[1])
            stats[name + "_" + role + "_missing"] = int(page not in pair)
    stats["both_hit"] = int(ok["lexical"] and ok["bridge"])
    stats["both_miss"] = int(not ok["lexical"] and not ok["bridge"])
    stats["bridge_only"] = int(ok["bridge"] and not ok["lexical"])
    stats["lexical_only"] = int(ok["lexical"] and not ok["bridge"])
    stats["changed_set"] = int(set(direct) != set(bridge))
    stats["reordered_only"] = int(direct == bridge[::-1])
    return stats


def _empty():
    return {scope: {task: Counter() for task in _TASKS} for scope in ("first_query", "all_queries")}


def _score(rows, tokens, tags=None):
    scores = _empty()
    for i, row in enumerate(rows):
        task = row["task"]
        if task == "plain":
            _check(not row["answers"])
            continue
        index = PrefixIndex(bucket_bits=20)
        prev = 0
        for j, (cut, support) in enumerate(_labels(row, tags)):
            prefix = tokens[i, :cut]
            _check(prefix.size == cut and int(prefix.max()) < 248070)
            # Both routes see exactly the same committed prefix. Never pass
            # a label, query start, answer slot, future token or row type.
            direct = lexical(prefix)
            index.extend(prefix[prev:])
            choice = index.select(policy="guarded")
            bridge = choice.selected
            for pair in (direct, bridge):
                _check(len(set(pair)) == 2 and min(pair) >= 0 and max(pair) < cut // PAGE - 1)
            _check(choice.posting_ids <= 62 and choice.frequency_reads <= 30)
            metrics = _record(task, support, direct, bridge)
            scores["all_queries"][task].update(metrics)
            if not j:
                scores["first_query"][task].update(metrics)
            prev = cut
    if tags is not None:
        _check(not tags)
    return scores


def replay(training_root):
    root = _root(training_root)
    # Verify every pinned release before opening annotations or token arrays.
    manifests = [_manifest(root, p, d) for p, _, d in _RELEASES]
    labels = _verified(root.parent / "hl-next16/raw/links.jsonl", _LINKS)
    tags = {row["slot"]: row for row in map(json.loads, labels.splitlines())}
    _check(len(tags) == len(labels.splitlines()) == _LINKED)
    result = {}
    pooled = _empty()
    for (part, cohort, _), release in zip(_RELEASES, manifests, strict=True):
        path = root / part
        rows = json.loads(_verified(path / "rows.json", release["rows"]))
        _check(len(rows) == _ROWS and Counter(row["task"] for row in rows) == release["tasks"])
        data = _tokens(path / "tokens.u32", release["tokens"])
        counts = _score(rows, data, tags if cohort == "screen" else None)
        del data
        for scope, sub in counts.items():
            for task, values in sub.items():
                expected = release["tasks"][task] * (1 if scope == "first_query" else _QUERIES)
                _check(values["queries"] == expected)
                pooled[scope][task].update(values)
        result[cohort] = counts
    return {"training_only": result, "pooled": pooled}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--training-root", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = replay(args.training_root)
    except (ValueError, KeyError, TypeError, OSError, IndexError, RuntimeError, OverflowError):
        parser.exit(
            2, "Training replay rejected the input. Verify the original training release.\n"
        )
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
