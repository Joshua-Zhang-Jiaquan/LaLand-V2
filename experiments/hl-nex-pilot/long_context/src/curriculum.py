"""Freeze long records with verifiable distant supervision and masked query prompts."""

import json, random, shutil, sys
from collections import Counter
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from laland.hl_config import seed
from laland.hl_data import describe
from laland.data import checksum
from laland.hl_context import requests
from sample import read, sha, require, N, SHORT

POSITIONS = 4096 * N
LINKED = 1024 * N
COUNT = 16


def assign(records):
    ordered = sorted(
        (r for r in records if r["split"] == "train"),
        key=lambda r: (seed("order", 42, r["doc"]), r["doc"]),
    )
    require(len(ordered) == 4096, "training count")
    mandatory = [i for i, r in enumerate(ordered) if r["source"] in SHORT]
    optional = [i for i, r in enumerate(ordered) if r["source"] not in SHORT]
    indices = sorted(mandatory + random.Random(1378).sample(optional, 1024 - len(mandatory)))
    return {ordered[i]["doc"]: t for i, t in zip(indices, requests(N, LINKED), strict=True)}


def masks(intervals, n=N):
    result = []
    start = 0
    for a, b in intervals:
        require(start < a < b <= n and (a - 1) % 8 == 0, "answer alignment")
        result.append([start, a])
        start = b
    if start < n:
        result.append([start, n])
    return result


def link(ids, task, meta, tok):
    """Add controlled key recall, two-hop lookup, two-term sums or overwritten bindings."""
    rng = random.Random(seed("linked-v1", meta["doc"]))
    out = ids.copy()
    zh = meta["source"] == "zh_cc"

    def enc(text):
        return tok.encode(text, add_special_tokens=False).ids

    def put(pos, values):
        require(0 <= pos and pos + len(values) <= N, "index")
        out[pos : pos + len(values)] = values

    def unique(width):
        # Use the withheld tail for natural fragments. Avoid putting a duplicate elsewhere.
        while starts:
            start = starts.pop()
            val = ids[start : start + width].tolist()
            buf = np.asarray(val, dtype="<u4").tobytes()
            if (
                len(set(val)) >= min(3, width)
                and buf not in out[:14336].tobytes()
                and buf not in used
            ):
                used.add(buf)
                return val
        for _ in range(100):
            val = [rng.choice(pool) for _ in range(width)]
            buf = np.asarray(val, dtype="<u4").tobytes()
            if (
                len(set(val)) >= min(3, width)
                and buf not in out[:14336].tobytes()
                and buf not in used
            ):
                used.add(buf)
                return val
        raise ValueError("no fresh span")

    used = set()
    # The original tail is a source of disjoint fragments only. No unmodified
    # tail survives in the prompt, so repeated answers cannot be read locally.
    out[14336:] = ids[10240:12288]
    starts = list(range(14336, N - 8, 8))
    rng.shuffle(starts)
    pool = sorted(set(ids.tolist()) | set(enc("abcdefghijklmnopqrstuvwxyz 0123456789")))
    first = rng.sample(range(2, 42), COUNT)
    second = rng.sample(range(45, 78), COUNT)
    active = []
    annotations = []
    # 16 query slots in the final 2K. The immediately preceding anchor consumes the full key.
    for j in range(COUNT):
        pos = first[j] * 128
        other = second[j] * 128
        ans_pos = 14336 + j * 128 + 105
        key = unique(8)
        if task == "span":
            answer = unique(4)
            one = key + answer
            prompt = key
            evidence = [pos]
        elif task == "related":
            alias = unique(8)
            answer = unique(4)
            one = key + alias
            two = alias + answer
            prompt = enc("\n关联查询：" if zh else "\nFollow both entries: ") + key
            evidence = [pos, other]
        elif task == "update":
            old = unique(4)
            answer = unique(4)
            one = key + old
            two = key + answer
            prompt = enc("\n最新记录：" if zh else "\nLatest entry: ") + key
            evidence = [pos, other]
        elif task == "math":
            a, b = rng.sample(range(100, 1000), 2)
            one = key + enc(f" x={a}\n")
            two = key + enc(f" y={b}\n")
            prompt = enc("\n计算 x+y：" if zh else "\nCompute x+y for ") + key + enc(" =")
            answer = enc(str(a + b))
            require(int(tok.decode(answer)) == a + b, "sum")
            evidence = [pos, other]
        else:
            raise ValueError(task)
        require(len(one) < 128 and len(prompt) < 104 and len(answer) < 23, "slot size")
        put(pos, one)
        if len(evidence) > 1:
            require(len(two) < 128, "evidence size")
            put(other, two)
        put(ans_pos - len(prompt), prompt)
        put(ans_pos, answer)
        active.append((ans_pos, ans_pos + len(answer)))
        annotations.append(
            dict(evidence=evidence, query_start=ans_pos - len(prompt), answer=active[-1])
        )
    for ann in annotations:
        a, b = ann["answer"]
        q = ann["query_start"]
        pos = ann["evidence"][0]
        right = out[a:b]
        if task == "span":
            require(
                np.array_equal(out[a - 8 : a], out[pos : pos + 8])
                and np.array_equal(right, out[pos + 8 : pos + 12]),
                "span mismatch",
            )
        if task in ("related", "update"):
            other = ann["evidence"][1]
            require(np.array_equal(out[a - 8 : a], out[pos : pos + 8]), "key mismatch")
            shift = 8 if task == "related" else 0
            require(
                np.array_equal(out[pos + shift : pos + shift + 8], out[other : other + 8]),
                "link mismatch",
            )
            require(np.array_equal(right, out[other + 8 : other + 12]), "answer mismatch")
            if task == "update":
                require(not np.array_equal(right, out[pos + 8 : pos + 12]), "stale answer")
        if task == "math":
            import re

            other = ann["evidence"][1]
            left = tok.decode(out[pos + 8 : pos + 28].tolist())
            right_text = tok.decode(out[other + 8 : other + 28].tolist())
            x = int(re.match(r" x=(\d+)\n", left)[1])
            y = int(re.match(r" y=(\d+)\n", right_text)[1])
            require(np.array_equal(out[pos : pos + 8], out[other : other + 8]), "operand key")
            end = a - len(enc(" ="))
            require(np.array_equal(out[end - 8 : end], out[pos : pos + 8]), "query key")
            require(int(tok.decode(right.tolist())) == x + y, "encoded sum")
        require(ann["query_start"] - max(ann["evidence"]) > 4096, "insufficient separation")
    return out, masks(active), annotations


def build(base, samples, out):
    info = read(samples / "release.json")
    require(
        checksum(samples / "records.jsonl") == info["records"]
        and checksum(samples / "source.u32") == info["payload"],
        "changed sample",
    )
    records = [json.loads(line) for line in (samples / "records.jsonl").read_text().splitlines()]
    task_by_doc = assign(records)
    tok = Tokenizer.from_file(str(base / "tokenizer.json"))
    out.mkdir()
    for name in ["exclude.txt", "tokenizer.json"]:
        shutil.copyfile(base / name, out / name)
    old = read(base / "input.json")
    rows = []
    seen = set()
    with (samples / "source.u32").open("rb") as f, (out / "tokens.u32").open("xb") as dest, (
        out / "links.jsonl"
    ).open("x") as tags:
        for i, r in enumerate(records):
            ids = np.fromfile(f, dtype="<u4", count=N)
            require(i == r["slot"] and sha(ids) == r["hash"], "wrong record")
            task = task_by_doc.get(r["doc"], "plain")
            if task == "plain":
                require(len(r["items"]) == 1, "cross-document plain record")
                mask = []
            else:
                require(r["split"] == "train", "sealed record")
                ids, mask, annotations = link(ids, task, r, tok)
                tags.write(json.dumps(dict(slot=i, task=task, links=annotations)) + "\n")
            h = sha(ids)
            require(h not in seen, "duplicate")
            seen.add(h)
            ids.tofile(dest)
            rows.append(
                (r["doc"], r["group"], r["source"], r["split"], "main", i * N, N, mask, task)
            )
    schema = pa.schema(
        [(k, pa.string()) for k in ("document", "group", "source", "split", "shard")]
        + [
            ("offset", pa.int64()),
            ("length", pa.int64()),
            ("masked", pa.list_(pa.list_(pa.int64()))),
            ("task", pa.string()),
        ]
    )
    pq.write_table(
        pa.Table.from_arrays(
            [pa.array(v, type=t.type) for v, t in zip(zip(*rows), schema, strict=True)],
            schema=schema,
        ),
        out / "index.parquet",
    )
    revision = (
        "nex16-dev1-" + checksum(samples / "release.json") + "-" + checksum(out / "links.jsonl")
    )
    (out / "holdouts.json").write_text(
        json.dumps(dict(revision=revision, complete=True, intervals=[]))
    )
    result = dict(
        old,
        revision=revision,
        raw_tokens=N * len(rows),
        index=describe(out / "index.parquet"),
        shards=[dict(describe(out / "tokens.u32"), id="main", tokens=N * len(rows))],
        holdouts=describe(out / "holdouts.json"),
    )
    (out / "input.json").write_text(json.dumps(result, indent=2))
    print(Counter(task_by_doc.values()))


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
