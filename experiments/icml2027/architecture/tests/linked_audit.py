"""Read only three pinned 16K training bundles and emit aggregate binding diagnostics."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


RELEASES = {
    "screen": "2c98e65cd02fa7174fc21e00255d01bc30a4d43f99651aaffca6d3c1df68abf1",
    "part-00129": "5538bdf4b2f9c67a06e788daee9c76e9c350e297dca41058a56fa943d09f3171",
    "part-04609": "ff41e417993125caf9b18e3648097b00e6c3a29c0831df7e9936c3b514dad5cc",
}
LINKS = "ce5f40bada0c30243343b51031c2bed2377f432defb86e87526a76c39f6fb75d"


def verify(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"unexpected training release artifact {path.name}")


def expected_hit(scores, gold, k):
    """Fractional credit under uniform tie-breaking at the retrieval cutoff."""
    better = int((scores > scores[gold]).sum())
    tied = int((scores == scores[gold]).sum())
    return min(1.0, max(0, k - better) / tied)


def probe_prefix(x, a, gold):
    # Only visible history contributes. The evidence ID is used solely in scoring.
    pages = x[: a - 16].reshape(-1, 16)
    result = {"queries": 1}
    for length in [1, 8, 16]:
        key = x[a - length : a]
        scores = sum((pages == token).any(1).astype(np.int32) for token in np.unique(key))
        result[f"ending_{length}_page_top2"] = expected_hit(scores, gold // 16, 2)
        if length == 1:
            result["pages_sharing_final_token"] = int((scores > 0).sum())
        elif length == 16:
            regions = x[: a // 128 * 128].reshape(-1, 128)
            coarse = sum((regions == token).any(1).astype(np.int32) for token in np.unique(key))
            result["ending_16_region_top4"] = expected_hit(coarse, gold // 128, 4)
    return result


def audit(root):
    path = root.parent / "hl-next16/raw/links.jsonl"
    verify(path, LINKS)
    screen_rows = {r["slot"]: r for r in map(json.loads, path.read_text().splitlines())}
    if len(screen_rows) != 1024:
        raise ValueError("unexpected training screen link count")
    summaries = {}
    for part, digest in RELEASES.items():
        bundle = root / part
        verify(bundle / "release.json", digest)
        release = json.loads((bundle / "release.json").read_text())
        if (release["count"], release["width"]) != (4096, 16384):
            raise ValueError("unexpected training bundle size")
        verify(bundle / "rows.json", release["rows"])
        verify(bundle / "tokens.u32", release["tokens"])
        rows = json.loads((bundle / "rows.json").read_text())
        tokens = np.memmap(bundle / "tokens.u32", dtype="<u4", mode="r", shape=(4096, 16384))
        stats = defaultdict(Counter)
        hits = Counter()
        for i, row in enumerate(rows):
            task = row["task"]
            if task == "plain":
                continue
            x = tokens[i]
            links = screen_rows[row["slot"]]["links"] if part == "screen" else row["annotations"]
            stat = stats[task]
            stat["rows"] += 1
            ends = Counter(int(x[a - 1]) for a, b in row["answers"])
            for j, ((a, b), link) in enumerate(zip(row["answers"], links, strict=True)):
                shift = 9 if part == "screen" else 0
                if link["answer"] != [a + shift, b + shift] or a % 32:
                    raise ValueError("answer misalignment")
                pages = link["evidence"]
                if not all(p % 16 == 0 and p + 16 < a for p in pages):
                    raise ValueError("non-prefix evidence")
                answer = tuple(map(int, x[a:b]))
                first = tuple(map(int, x[pages[0] : pages[0] + 16]))
                final = tuple(map(int, x[pages[-1] : pages[-1] + 16]))
                history = set(final if task == "update" else first + final)
                match = next(
                    (j for j in range(17 - len(answer)) if final[j : j + len(answer)] == answer), -1
                )
                stat["examples"] += 1
                stat["reply_tokens"] += len(answer)
                stat["four_distinct"] += int(len(set(answer)) == 4)
                stat["reply_all_equal"] += int(len(set(answer)) == 1)
                stat["all_ids_available"] += int(set(answer) <= history)
                stat["contiguous_reply"] += int(match >= 0)
                stat["source_offset_8"] += int(final[8 : 8 + len(answer)] == answer)
                stat["key_ends_prompt"] += int(first[:8] == tuple(x[a - 8 : a]))
                stat["same_last_prompt_token_in_row"] += int(ends[int(x[a - 1])] > 1)
                if task == "span" and j == 0:
                    hits.update(probe_prefix(x, a, pages[0]))
        summaries[part] = {
            "tasks": dict(stats),
            "span_prefix_probe": {
                k: (v if k == "queries" else round(v / hits["queries"], 6)) for k, v in hits.items()
            },
        }
    return summaries


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--training-root", required=True, type=Path)
    print(json.dumps(audit(p.parse_args().training_root), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
