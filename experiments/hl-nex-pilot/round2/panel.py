"""Build a separate, development-only 16K panel from unused Nex-N3 shards."""

import hashlib, json, random, sqlite3, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from laland.curation import Exclusions, load_exclusions, normalized, problem_stem


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(b):
    if not b:
        raise ValueError("broken panel invariant")


def read(p):
    return json.loads(p.read_text())


def build(raw, store, out):
    out.mkdir()
    ref = read(raw / "provenance.json")
    frozen = read(store / "manifest.json")
    check(
        sha(raw / "input.json") == frozen["manifest"]
        and sha(store / "ledger.sqlite") == frozen["ledger"]
    )
    m = read(raw / "input.json")
    check(m["revision"].endswith(sha(raw / "provenance.json")))
    for k in ("exclusions", "tokenizer"):
        check(sha(raw / m[k]["path"]) == m[k]["sha256"])
    tok = Tokenizer.from_file(str(raw / m["tokenizer"]["path"]))
    reject = Exclusions(load_exclusions(raw / m["exclusions"]["path"]))
    data = Path(ref["stage"])
    check(sha(data) == ref["index_digest"])
    db = sqlite3.connect(
        (store / "ledger.sqlite").resolve().as_uri() + "?immutable=1&mode=ro", uri=True
    )
    skip = set(ref["excluded_paths"]) | {row[3] for row in ref["ranges"]}
    groups = defaultdict(list)
    p = pq.ParquetFile(data)
    for i in range(p.num_row_groups):
        meta = p.metadata.row_group(i)
        f, _, n, t, s = (meta.column(k).statistics for k in range(5))
        if f.min != f.max or s.min != s.max or n.max < 16896 or t.min != 0 or t.max != 0:
            continue
        path = f.min + "/tokens.u32"
        if path in skip:
            continue
        domain = {"en": "english", "zh": "chinese", "math": "math", "qa": "qa"}.get(
            s.min.split("_")[0]
        )
        if domain:
            groups[domain].append((i, path, s.min))
    rng = random.Random(3815)
    manifest = []
    seen = set()
    prefixes = set()
    with (out / "panel.u32").open("xb") as w:
        for domain in ("english", "chinese", "math", "qa"):
            rows = groups[domain]
            rng.shuffle(rows)
            count = 0
            for i, path, src in rows:
                if path in skip:
                    continue
                col = p.read_row_group(i, columns=["offset", "length"])
                starts, lens = [x.to_numpy() for x in col.columns]
                choices = np.where((lens >= 16896) & (lens <= 131072))[0].tolist()
                rng.shuffle(choices)
                for j in choices:
                    start, n = int(starts[j]), int(lens[j])
                    ids = np.fromfile(path, dtype="<u4", offset=4 * start, count=n)
                    check(len(ids) == n and int(ids.max()) < frozen["text_vocab"])
                    h = hashlib.sha256(ids).hexdigest()
                    # New evaluation-only shards. Respect the pilot's reserved hash buckets.
                    if 5 <= int(h[:8], 16) % 1000 < 15 or h in seen:
                        continue
                    if db.execute(
                        "SELECT 1 FROM docs WHERE content=? OR grp=? OR doc=? LIMIT 1",
                        (h, h, f"{i}-{start}"),
                    ).fetchone():
                        continue
                    text = tok.decode(ids.tolist(), skip_special_tokens=False)
                    norm = normalized(text)
                    if reject.matches(norm, [norm, problem_stem(text)]):
                        continue
                    prefix = hashlib.sha256(normalized(text[:2048]).encode()).hexdigest()
                    if prefix in prefixes:
                        continue
                    ids[:16896].tofile(w)
                    manifest.append(
                        dict(
                            domain=domain,
                            src=src,
                            index=i,
                            path=path,
                            offset=start,
                            length=n,
                            content=h,
                        )
                    )
                    seen.add(h)
                    prefixes.add(prefix)
                    skip.add(path)
                    count += 1
                    if count % 16 == 0:
                        print(domain, count, flush=True)
                    break
                if count == 64:
                    break
            check(count == 64)
    check(len(skip.intersection({r["path"] for r in manifest})) == 256)
    check((out / "panel.u32").stat().st_size == 256 * 16896 * 4)
    (out / "private.json").write_text(json.dumps(manifest, indent=2))
    (out / "release.json").write_text(
        json.dumps(
            dict(
                sha256=sha(out / "panel.u32"),
                private=sha(out / "private.json"),
                documents=256,
                split="dev",
                seed=3815,
                store=sha(store / "manifest.json"),
            ),
            indent=2,
        )
    )
    print("released", flush=True)


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
