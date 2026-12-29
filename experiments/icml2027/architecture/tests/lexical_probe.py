"""Bounded lexical routing simulator. Index and rank use only the clean prefix."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from architecture.tests.linked_audit import RELEASES, verify


BUCKETS = 1 << 18
PAGE = 16
PROBES = (2 * PAGE - 1) * 2


def grams(x):
    # Concatenate two 18-bit IDs to retain exact identity for reranking.
    return x, (x[..., :-1] << 18) | x[..., 1:]


def bucket(level, values):
    if level == 0:
        return values
    a, b = values >> 18, values & (BUCKETS - 1)
    return ((a * 1000003) ^ (b * 104729)) & (BUCKETS - 1)


class Lexical:
    """Two latest admissible page IDs for each unigram and adjacent pair."""

    def __init__(self, boundary=False):
        self.boundary = boundary
        self.table = np.full((2, BUCKETS, 3), -1, dtype=np.int32)

    def build(self, pages):
        """Offline prefill using a sorted last-three-distinct reduction per bucket."""
        if (
            pages.ndim != 2
            or pages.shape[1] != PAGE
            or len(pages) > 32768
            or not np.issubdtype(pages.dtype, np.integer)
            or (pages < 0).any()
            or (pages >= BUCKETS).any()
        ):
            raise ValueError("expected completed pages with 18-bit token IDs")
        self.table.fill(-1)
        count = len(pages)
        if not count:
            return
        page = np.arange(count, dtype=np.int64)[:, None]
        for level, values in enumerate(grams(pages.astype(np.int64))):
            entries = np.unique(bucket(level, values) * count + page)
            slots = entries // count
            last = np.flatnonzero(np.r_[slots[1:] != slots[:-1], True])
            indices = last[:, None] - np.arange(3)
            found = indices.clip(min=0)
            good = (indices >= 0) & (slots[found] == slots[last, None])
            self.table[level, slots[last]] = np.where(good, entries[found] % count, -1)

    def query(self, pages):
        """The automatically read last complete page probes its own prefix index."""
        if len(pages) < 2:
            return np.empty(0, dtype=np.int64)
        recent = len(pages) - 1
        query = grams(pages[recent].astype(np.int64))
        # The most recent posting is always the query page itself. Read the
        # two previous distinct pages per key. No scan of historical page IDs.
        hits = [self.table[level, bucket(level, ids), 1:] for level, ids in enumerate(query)]
        raw = np.concatenate(hits).reshape(-1)
        if len(raw) != PROBES or (raw >= recent).any():
            raise ValueError("invalid prefix index")
        candidates = np.unique(raw[raw >= 0])
        if len(candidates):
            values = grams(pages[candidates].astype(np.int64))
            score = np.zeros(len(candidates), dtype=np.int64)
            for level, (keys, source) in enumerate(zip(query, values, strict=True)):
                # Exact comparison removes accidental pair-hash collisions.
                unique, which = np.unique(keys, return_inverse=True)
                matches = (source[:, :, None] == unique).any(1)
                weights = np.ones(len(unique), dtype=np.int64)
                if self.boundary:
                    # Smooth recency weighting across every visible slot.
                    factors = PAGE + level + np.arange(len(keys))
                    np.maximum.at(weights, which, factors)
                score += (level + 1) * (matches * weights).sum(1)
            order = np.lexsort((-candidates, -score))
            candidates = candidates[order[score[order] > 0]]
        # Match the general recency fallback when the lexical neighborhood is empty.
        for page in range(recent - 1, max(-1, recent - 3), -1):
            if len(candidates) < 2 and page not in candidates:
                candidates = np.append(candidates, page)
        return candidates

    def select(self, prefix):
        if prefix.ndim != 1 or len(prefix) % PAGE:
            raise ValueError("prefix must contain only completed pages")
        pages = prefix.reshape(-1, PAGE)
        self.build(pages)
        return self.query(pages)


def measure(root, boundary=False):
    result = {}
    router = Lexical(boundary)
    for part, digest in RELEASES.items():
        path = root / part
        verify(path / "release.json", digest)
        release = json.loads((path / "release.json").read_text())
        verify(path / "rows.json", release["rows"])
        verify(path / "tokens.u32", release["tokens"])
        rows = json.loads((path / "rows.json").read_text())
        tokens = np.memmap(path / "tokens.u32", dtype="<u4", mode="r", shape=(4096, 16384))
        if part == "screen":
            from architecture.tests.linked_audit import LINKS

            annotations = root.parent / "hl-next16/raw/links.jsonl"
            verify(annotations, LINKS)
            tags = {r["slot"]: r for r in map(json.loads, annotations.read_text().splitlines())}
        stats = defaultdict(Counter)
        for i, row in enumerate(rows):
            task = row["task"]
            if task == "plain":
                continue
            # Evaluate the same first query per row as the narrow lexical diagnostic.
            a = row["answers"][0][0]
            ranked = router.select(tokens[i, :a])
            # Only the scorer accesses task-specific labels and evidence positions.
            link = tags[row["slot"]]["links"][0] if part == "screen" else row["annotations"][0]
            pages = [p // PAGE for p in link["evidence"]]
            required = pages[-1:] if task == "update" else pages
            s = stats[task]
            s["queries"] += 1
            s["valid_candidates"] += len(ranked)
            s["all_required_candidates"] += int(set(required) <= set(ranked))
            s["all_required_top2"] += int(set(required) <= set(ranked[:2]))
            s["any_required_first"] += int(ranked[0] in required)
            if task != "math":
                s["reply_page_first"] += int(ranked[0] == pages[-1])
                s["reply_page_second"] += int(ranked[1] == pages[-1])
            if task == "span":
                # Audit only. The selector has already finished and has never
                # seen either the answer offsets or these source annotations.
                q = link["query_start"] - (9 if part == "screen" else 0)
                context = tokens[i, a - PAGE : q]
                start = ranked[0] * PAGE
                chosen = tokens[i, start : start + PAGE]
                copied = 0 < len(context) <= PAGE and any(
                    np.array_equal(chosen[j : j + len(context)], context)
                    for j in range(PAGE - len(context) + 1)
                )
                s["distractor_has_prequery_run"] += int(copied and ranked[0] != pages[0])
            if task == "update":
                s["stale_first"] += int(ranked[0] == pages[0])
        result[part] = dict(stats)
    return {
        "boundary": boundary,
        "training": result,
        "max_candidates": PROBES,
        "index_bytes": router.table.nbytes,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-root", type=Path, required=True)
    parser.add_argument("--boundary", action="store_true")
    args = parser.parse_args()
    print(json.dumps(measure(args.training_root, args.boundary), sort_keys=True, indent=2))
