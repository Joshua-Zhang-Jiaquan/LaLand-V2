"""Select independent source material from staged uint32 Nex shards. Keep lineage private."""

import hashlib, json, random, sqlite3, sys
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from laland.curation import Exclusions, load_exclusions, normalized, problem_stem
from laland.data import checksum

N = 16384
SHORT = {"qa_llama_nemotron_text", "qa_llama_nemotron_messages"}


def read(path):
    return json.loads(path.read_text())


def sha(x):
    return hashlib.sha256(x).hexdigest()


def require(x, why):
    if not x:
        raise ValueError(why)


def mix(ref):
    # Proportional to the pilot's actual token inventory with largest-remainder rounding.
    counts = Counter()
    for _, src, _, _, _, n in ref["ranges"]:
        counts[src] += n
    want = {s: 4096 * v / sum(counts.values()) for s, v in counts.items()}
    n = {s: int(x) for s, x in want.items()}
    for s in sorted(n, key=lambda s: n[s] - want[s])[: 4096 - sum(n.values())]:
        n[s] += 1
    return n


def build(v, out):
    raw = v / "hl-pilot-fe920d6/raw"
    store = v / "hl-cache-fe920d6/store"
    panel = v / "hl-round2/panel"
    ref = read(raw / "provenance.json")
    m = read(raw / "input.json")
    report = read(store / "manifest.json")
    require(
        checksum(raw / "input.json") == report["manifest"]
        and m["revision"].endswith(checksum(raw / "provenance.json")),
        "original source",
    )
    require(checksum(store / "ledger.sqlite") == report["ledger"], "ledger")
    for k in ("tokenizer", "exclusions"):
        require(checksum(raw / m[k]["path"]) == m[k]["sha256"], k)
    require(checksum(panel / "private.json") == read(panel / "release.json")["private"], "panel")
    dev = read(panel / "private.json")
    avoid = set(ref["excluded_paths"]) | {r[3] for r in ref["ranges"]} | {r["path"] for r in dev}
    known = {r["content"] for r in dev}
    spans = {sha(x[:N]) for x in np.fromfile(panel / "panel.u32", dtype="<u4").reshape(256, -1)}
    db = sqlite3.connect(
        (store / "ledger.sqlite").resolve().as_uri() + "?immutable=1&mode=ro", uri=True
    )
    tok = Tokenizer.from_file(str(raw / m["tokenizer"]["path"]))
    reject = Exclusions(load_exclusions(raw / m["exclusions"]["path"]))
    source = Path(ref["stage"])
    require(checksum(source) == ref["index_digest"], "index digest")
    p = pq.ParquetFile(source)
    groups = defaultdict(list)
    for i in range(p.num_row_groups):
        meta = p.metadata.row_group(i)
        f, _, n, t, s = (meta.column(k).statistics for k in range(5))
        if f.min != f.max or s.min != s.max or t.min != 0 or t.max != 0:
            continue
        path = f.min + "/tokens.u32"
        if path in avoid or (s.min not in SHORT and n.max < N):
            continue
        groups[s.min].append((i, path))
    rng = random.Random(1378)
    out.mkdir()
    n = mix(ref)
    used_paths = set()
    prefixes = set()
    records = []

    def stream(src):
        queue = sorted(groups[src])
        rng.shuffle(queue)
        for i, path in queue:
            if path in used_paths:
                continue
            col = p.read_row_group(i, columns=["offset", "length"], use_threads=False)
            a, b = [x.to_numpy() for x in col.columns]
            lim = 512 if src in SHORT else N
            choices = np.where((b >= lim) & (b <= 131072))[0].tolist()
            rng.shuffle(choices)
            for j in choices[: 512 if src == "math_l5_ultradata" else 128]:
                start, size = int(a[j]), int(b[j])
                ids = np.fromfile(path, dtype="<u4", offset=start * 4, count=size)
                require(
                    len(ids) == size and int(ids.max()) < report["text_vocab"], "invalid tokens"
                )
                h = sha(ids)
                if int(h[:8], 16) % 1000 < 15 or h in known or sha(ids[:N]) in spans:
                    continue
                name = f"{i}-{start}"
                if db.execute(
                    "select 1 from docs where doc=? or grp=? or content=? limit 1", (name, h, h)
                ).fetchone():
                    continue
                text = tok.decode(ids.tolist(), skip_special_tokens=False)
                key = sha(normalized(text[:2048]).encode())
                if key in prefixes:
                    continue
                if reject.matches(normalized(text), [normalized(text), problem_stem(text)]):
                    continue
                prefixes.add(key)
                known.add(h)
                used_paths.add(path)
                yield ids, dict(doc=name, path=path, start=start, length=size, hash=h)

    with (out / "source.u32").open("xb") as file, (out / "records.jsonl").open("x") as log:
        # Reserve separate fresh shards by split before examples are chosen. No previous heldout data.
        for split in ["dev", "confirmation", "test", "train"]:
            targets = (
                n
                if split == "train"
                else {
                    s: (8 if split == "dev" else 2)
                    for s in ["en_cc", "zh_cc", "math_l4_ultradata", "qa_megascience_longcot"]
                }
            )
            for src, amount in sorted(targets.items()):
                pool = stream(src)
                for j in range(amount):
                    pieces = []
                    items = []
                    remaining = N
                    while remaining > 0:
                        try:
                            ids, item = next(pool)
                        except StopIteration as e:
                            raise ValueError(
                                f"Insufficient {split} {src} material after {j} complete windows"
                            ) from e
                        take = min(len(ids), remaining)
                        pieces.append(ids[:take])
                        items.append(dict(item, take=take))
                        remaining -= take
                    ids = np.concatenate(pieces)
                    h = sha(ids)
                    require(
                        h not in spans
                        and not db.execute(
                            "select 1 from docs where content=? limit 1", (h,)
                        ).fetchone(),
                        "duplicate window",
                    )
                    spans.add(h)
                    record = dict(
                        slot=len(records),
                        source=src,
                        split=split,
                        hash=h,
                        items=items,
                        doc=items[0]["doc"],
                        group=items[0]["hash"],
                    )
                    records.append(record)
                    ids.tofile(file)
                    log.write(json.dumps(record) + "\n")
                file.flush()
                log.flush()
                print(split, src, amount, len(records), flush=True)
    require(len(records) == 4144, "count")
    require(len({r["doc"] for r in records}) == 4144, "ids")
    (out / "release.json").write_text(
        json.dumps(
            dict(
                counts=n,
                shards=len(used_paths),
                records=checksum(out / "records.jsonl"),
                payload=checksum(out / "source.u32"),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
