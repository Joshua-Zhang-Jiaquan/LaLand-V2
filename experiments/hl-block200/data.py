"""Immutable training bundles. Only the development panel is used for scoring."""

import hashlib, json, random, sys, os
from pathlib import Path
from collections import Counter
import numpy as np

PANEL = "214f5ce73b76a915f2a27026cdfb9a7b8d6ad7ffa026a03a56e34c53d0095dd2"
TOKENIZER = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
STAGES = [
    (16384, 8833, 32),
    (65536, 2048, 16),
    (131072, 512, 16),
    (262144, 256, 16),
    (524288, 128, 16),
]
TOTAL = 10**10
SCREEN = 128


def schedule():
    for i, (width, steps, batch) in enumerate(STAGES):
        for _ in range(steps):
            yield i, width, batch
        if i == 0:
            yield i, 15936, 16


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def check(v, msg):
    if not v:
        raise ValueError(msg)


def save(path, d):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(d, allow_nan=False, sort_keys=True, indent=2))
    tmp.replace(path)


def realign(ids, source, links):
    x = ids.copy()
    labels = []
    for ann in links:
        a, b = ann["answer"]
        q = ann["query_start"]
        check(a % 32 == 9 and a - q <= 32 and b - a in (3, 4), "incompatible query")
        x[q - 9 : b - 9] = ids[q:b]
        x[b - 9 : b] = source[b - 9 : b]
        check(
            q - 9 - max(ann["evidence"]) > 4096 and np.array_equal(x[a - 9 : b - 9], ids[a:b]),
            "bad realignment",
        )
        labels.append([a - 9, b - 9])
    return x, labels


def release(dest, meta, width, dev=None):
    p = dest / "tokens.u32"
    check(p.stat().st_size == 4 * width * len(meta), "incomplete rows")
    save(dest / "rows.json", meta)
    r = dict(
        width=width,
        count=len(meta),
        positions=len(meta) * width,
        tasks=dict(Counter(x["task"] for x in meta)),
        tokens=sha(p),
        rows=sha(dest / "rows.json"),
        tokenizer=TOKENIZER,
        dev=dev,
    )
    save(dest / "release.json", r)
    print(r, flush=True)


def screen(base, panel, dest):
    import pyarrow.parquet as pq

    sel = base / "selected"
    raw = base / "raw"
    audit = read(base / "audit-AC.json")
    check(
        sha(base / "store/manifest.json") == audit["train_store_digest"]
        and sha(raw / "input.json") == read(base / "store/manifest.json")["manifest"],
        "manifest",
    )
    inp = read(raw / "input.json")
    for f, k in [("index.parquet", "index"), ("tokenizer.json", "tokenizer")]:
        check(sha(raw / f) == inp[k]["sha256"], f)
    check(
        sha(raw / "tokenizer.json") == TOKENIZER
        and sha(raw / "links.jsonl") == audit["linked_schedule_sha256"],
        "data version",
    )
    check(
        sha(raw / "tokens.u32") == inp["shards"][0]["sha256"]
        and sha(sel / "source.u32") == read(sel / "release.json")["payload"],
        "payload",
    )
    check(sha(panel / "panel.u32") == PANEL, "panel")
    dest.mkdir()
    records = pq.read_table(
        raw / "index.parquet", filters=[("split", "=", "train")], use_threads=False
    ).to_pylist()
    tags = {t["slot"]: t for t in map(json.loads, (raw / "links.jsonl").read_text().splitlines())}
    src = np.memmap(sel / "source.u32", mode="r", dtype="<u4").reshape(-1, 16384)
    train = np.memmap(raw / "tokens.u32", mode="r", dtype="<u4").reshape(-1, 16384)
    rng = random.Random(42)
    plain = [r for r in records if r["task"] == "plain"]
    linked = [r for r in records if r["task"] != "plain"]
    check((len(plain), len(linked)) == (3072, 1024), "bad inventory")
    for rows in [plain, linked]:
        rng.shuffle(rows)
    meta = []
    seen = set()
    with open(dest / "tokens.u32", "xb") as f:
        for i in range(128):
            rows = plain[24 * i : 24 * i + 24] + linked[8 * i : 8 * i + 8]
            rng.shuffle(rows)
            for row in rows:
                j = row["offset"] // 16384
                x = train[j]
                labels = []
                if row["task"] != "plain":
                    tag = tags.pop(j)
                    check(tag["task"] == row["task"], "annotation")
                    x, labels = realign(x, src[j], tag["links"])
                    check(len(labels) == 16, "query count")
                h = hashlib.sha256(x).digest()
                check(h not in seen and x.max() < 248070, "duplicate or invalid id")
                seen.add(h)
                x.tofile(f)
                meta.append(dict(slot=j, task=row["task"], source=row["source"], answers=labels))
    check(not tags and sum(b - a for r in meta for a, b in r["answers"]) == 64240, "target count")
    release(dest, meta, 16384, PANEL)


class Bundle:
    def __init__(self, path):
        self.path = path
        self.info = r = read(path / "release.json")
        check(
            r["tokenizer"] == TOKENIZER
            and sha(path / "tokens.u32") == r["tokens"]
            and sha(path / "rows.json") == r["rows"],
            "changed data",
        )
        self.rows = read(path / "rows.json")
        self.x = np.memmap(path / "tokens.u32", mode="r", dtype="<u4").reshape(
            r["count"], r["width"]
        )
        check(len(self.rows) == len(self.x), "length")

    def get(self, index):
        row = self.rows[index]
        x = self.x[index].astype("int64")
        active = np.zeros(len(x), bool)
        for a, b in row["answers"]:
            check(a % 32 == 0 and a < b <= min(a + 32, len(x)), "answer outside block")
            active[a:b] = True
        check(bool(active.any()) == (row["task"] != "plain") and x.max() < 248070, "bad labels")
        return x, active


if __name__ == "__main__":
    screen(*map(Path, sys.argv[1:]))


def bundles():
    """start step (1-based), width, batch, update count."""
    start = 1
    for i, (width, steps, batch) in enumerate(STAGES):
        while steps:
            size = min(steps, 128, 2**27 // (width * batch))
            yield start, width, batch, size
            start += size
            steps -= size
        if i == 0:
            yield start, 15936, 16, 1
            start += 1


def bundle_path(root, start):
    return root / ("screen" if start == 1 else f"part-{start:05d}")
