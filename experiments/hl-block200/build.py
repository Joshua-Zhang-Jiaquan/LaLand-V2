"""Private Nex training continuation. Reserve the disjoint long development streams first."""

from collections import defaultdict
import hashlib, json, random, sqlite3, os, sys, fcntl, tempfile
from pathlib import Path
import pyarrow.parquet as pq
import numpy as np
from tokenizers import Tokenizer
from data import check, read, sha, release, bundles, bundle_path, TOKENIZER, PANEL
from links import link
from laland.curation import Exclusions, load_exclusions, normalized, problem_stem


def digest(x):
    return hashlib.sha256(x).hexdigest()


def build(root):
    v = root.parent
    raw = v / "hl-pilot-fe920d6/raw"
    z = v / "hl-next16"
    pilot = v / "hl-cache-fe920d6/store"
    panel = v / "hl-round2/panel"
    ref = read(raw / "provenance.json")
    m = read(raw / "input.json")
    freeze = read(pilot / "manifest.json")
    check(
        sha(raw / "input.json") == freeze["manifest"]
        and m["revision"].endswith(sha(raw / "provenance.json")),
        "pilot manifest",
    )
    check(sha(pilot / "ledger.sqlite") == freeze["ledger"], "ancestry")
    check(
        sha(panel / "panel.u32") == PANEL
        and sha(panel / "private.json") == read(panel / "release.json")["private"],
        "dev manifest",
    )
    check(
        sha(raw / "tokenizer.json") == TOKENIZER
        and sha(raw / "exclude.txt") == m["exclusions"]["sha256"],
        "vocabulary or exclusions",
    )
    check(
        sha(z / "selected/records.jsonl") == read(z / "selected/release.json")["records"], "screen"
    )
    tok = Tokenizer.from_file(str(raw / "tokenizer.json"))
    reject = Exclusions(load_exclusions(raw / "exclude.txt"))
    dev = read(panel / "private.json")
    avoid = set(ref["excluded_paths"]) | {x[3] for x in ref["ranges"]} | {x["path"] for x in dev}
    index = Path(ref["stage"])
    check(sha(index) == ref["index_digest"], "index")
    p = pq.ParquetFile(index)
    # Reconstruct the seen set from published bundles, never include incomplete attempts.
    temp = tempfile.TemporaryDirectory()
    db = sqlite3.connect(str(Path(temp.name) / "seen.sqlite"))
    db.execute("create table seen (h blob primary key) without rowid")

    def known(h):
        return db.execute("select 1 from seen where h=?", (bytes.fromhex(h),)).fetchone()

    def remember(h):
        db.execute("insert or ignore into seen values (?)", (bytes.fromhex(h),))

    for d in dev:
        remember(d["content"])
    for d in np.fromfile(panel / "panel.u32", dtype="<u4").reshape(256, -1):
        remember(digest(d[:16384]))
    for line in (z / "selected/records.jsonl").open():
        r = json.loads(line)
        remember(r["hash"])
        for it in r["items"]:
            remember(it["hash"])
            if r["split"] != "train":
                avoid.add(it["path"])
    original = sqlite3.connect(
        (pilot / "ledger.sqlite").as_uri() + "?mode=ro&immutable=1", uri=True
    )
    groups = defaultdict(list)
    for i in range(p.num_row_groups):
        f, _, n, t, s = [p.metadata.row_group(i).column(j).statistics for j in range(5)]
        if f.min != f.max or t.min != 0 or t.max != 0 or s.min != s.max or n.max < 1024:
            continue
        path = f.min + "/tokens.u32"
        if path not in avoid:
            groups[s.min].append((i, path))

    def stream(src):
        queue = sorted(groups[src])
        random.Random("v2-block-" + src).shuffle(queue)
        for i, path in queue:
            col = p.read_row_group(i, columns=["offset", "length"], use_threads=False)
            a, b = [x.to_numpy() for x in col.columns]
            data = np.memmap(path, mode="r", dtype="<u4")
            for j in np.flatnonzero((b >= 1024) & (b <= 1048576)):
                start = int(a[j])
                size = int(b[j])
                ids = data[start : start + size]
                h = digest(ids)
                if int(h[:8], 16) % 1000 < 15 or known(h) or known(digest(ids[:16384])):
                    continue
                name = f"{i}-{start}"
                if original.execute(
                    "select 1 from docs where doc=? or grp=? or content=? limit 1", (name, h, h)
                ).fetchone():
                    continue
                check(len(ids) == size and int(ids.max()) < 248070, "bad tokens")
                text = tok.decode(ids.tolist(), skip_special_tokens=False)
                key = digest(normalized(text[:2048]).encode())
                if known(key):
                    continue
                clean = normalized(text)
                if reject.matches(clean, [clean, problem_stem(text)]):
                    continue
                remember(h)
                remember(key)
                yield ids, dict(doc=name, hash=h, prefix=key, source=src)

    mix = read(z / "audit-AC.json")["source_windows"]
    pools = {src: stream(src) for src in mix}

    def material(domain, n, rng):
        members = []
        ids = np.empty(n, dtype="<u4")
        pos = 0
        while pos < n:
            active = [s for s in pools if s.startswith(domain + "_")]
            check(active, "exhausted " + domain)
            src = rng.choices(active, [mix[s] for s in active])[0]
            item = next(pools[src], None)
            if item is None:
                del pools[src]
                continue
            part, meta = item
            take = min(n - pos, len(part))
            ids[pos : pos + take] = part[:take]
            pos += take
            members.append(dict(meta, take=take))
        return ids, members

    plan = [(0, 524288, 40, 1)] + list(bundles())[1:]
    for start, n, batch, updates in plan:
        dest = root / "long-dev" if start == 0 else bundle_path(root, start)
        if dest.exists():
            r = read(dest / "release.json")
            check(
                r["width"] == n
                and r["count"] == batch * updates
                and sha(dest / "rows.json") == r["rows"]
                and sha(dest / "tokens.u32") == r["tokens"],
                "corrupt bundle",
            )
            for row in read(dest / "rows.json"):
                for it in row["members"]:
                    remember(it["hash"])
                    remember(it["prefix"])
                remember(row["hash"])
            db.commit()
            continue
        if (root / "pause-build").exists():
            return
        out = Path(tempfile.mkdtemp(prefix=".prepare-", dir=root))
        rows = []
        rng = random.Random(43000 + start)
        with (out / "tokens.u32").open("xb") as f:
            for u in range(updates):
                idx = list(range(batch))
                rng.shuffle(idx)
                for k in idx:
                    i = u * batch + k
                    domain = "en" if i < 20 else "zh"
                    if start:
                        domain = rng.choices(["en", "zh", "math", "qa"], [1134, 925, 1127, 910])[0]
                    x, items = material(domain, n, rng)
                    task = "plain"
                    labels = []
                    annotations = []
                    if start and k % 4 == 0:
                        # Allocate across the entire stage, including small bundles.
                        j = ((start - 1 + u) * (batch // 4) + k // 4) % 20
                        task = ["span", "related", "math", "update"][
                            int(j >= 8) + int(j >= 13) + int(j >= 17)
                        ]
                        x, labels, annotations = link(
                            x, task, dict(source=items[0]["source"], doc=items[0]["doc"]), tok
                        )
                    h = digest(x)
                    check(
                        not known(h) or (len(items) == 1 and items[0]["hash"] == h), "reused window"
                    )
                    remember(h)
                    x.tofile(f)
                    rows.append(
                        dict(
                            domain=domain,
                            task=task,
                            answers=labels,
                            annotations=annotations,
                            members=items,
                            hash=h,
                        )
                    )
                if u % 8 == 0:
                    print("building", start, u, len(rows), flush=True)
        release(out, rows, n, "constructed" if start == 0 else None)
        db.commit()
        out.rename(dest)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    lock = (root / "build.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    build(root)
