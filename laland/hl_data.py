"""Immutable Nex uint32 reader. Build the H/L ledger without fitting a tokenizer."""

import argparse
import hashlib
import json
import math
import os
import sqlite3
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .curation import Exclusions, load_exclusions, normalized, problem_stem
from .data import MIX, checksum
from .hl_config import batch_windows, digest, identity, seed

SPLITS = ("train", "dev", "confirmation", "test")
DOMAINS = ("english", "chinese", "math", "qa")
SCHEMA = "hl_nex_u32_v1"


def domain(src):
    if src not in MIX:
        raise ValueError(f"Unknown source {src}")
    return {"en_cc": "english", "zh_cc": "chinese"}.get(src, src.split("_")[0])


def validation_windows(corpus, split, limit):
    """Reserve a scored window for each domain, then fill in original replay order."""
    missing = set(DOMAINS)
    required = set()
    n = corpus.windows(split)
    for i in range(n):
        for p in corpus.window(i, split):
            name = domain(p["source"])
            if name in missing and np.any(p["active"][1:]):
                required.add(i)
                missing.remove(name)
        if not missing:
            break
    if missing or len(required) > limit:
        raise ValueError("Need scored examples from all four domains within validation budget")
    for i in range(min(limit, n)):
        if len(required) == limit:
            break
        required.add(i)
    return sorted(required)


def check_validation(metrics):
    if (
        not isinstance(metrics, dict)
        or set(metrics) != set(DOMAINS)
        or not all(type(v) in (float, int) and 0 < v < math.inf for v in metrics.values())
    ):
        raise ValueError("Need finite positive validation losses for all four domains")


def integer(n):
    if type(n) is not int or not 0 <= n < 2**61:
        raise ValueError("Invalid token index")
    return n


def verify_file(root, spec):
    p = root / spec["path"]
    if not p.is_file() or checksum(p) != spec["sha256"]:
        raise ValueError(f"Missing or altered file {p}")
    return p


def describe(path):
    return dict(path=path.name, sha256=checksum(path))


def inputs(path):
    path = Path(path)
    root = path.parent
    m = json.loads(path.read_text())
    if m["schema"] != SCHEMA or m["dtype"] != "<u4" or m["special_tokens"] != "as_stored":
        raise ValueError("Expected little-endian uint32 and as-stored boundaries")
    fixture = m["fixture"]
    if type(fixture) is not bool or m["vocab"] not in ((101, 248320) if fixture else (248320,)):
        raise ValueError("Invalid vocabulary")
    tok = None
    if not fixture:
        from tokenizers import Tokenizer

        ts = m["tokenizer"]
        if not ts.get("revision") or not m.get("revision") or ts["family"] != "qwen3.5":
            raise ValueError("Pin Qwen tokenizer and corpus revisions")
        tok = Tokenizer.from_file(str(verify_file(root, ts)))
        for tag in ["english", "chinese", "math", "code"]:
            text = ts["probes"][tag]["text"]
            ids = tok.encode(text, add_special_tokens=False).ids
            if (
                not text
                or ids != ts["probes"][tag]["ids"]
                or max(ids) >= m["vocab"]
                or tok.decode(ids, skip_special_tokens=False) != text
            ):
                raise ValueError("Tokenizer probe mismatch")
        # Qwen allocates padded embedding rows beyond its published text IDs.
        # Keep the original numbering. Only a contiguous, reversible prefix is valid.
        vocab = tok.get_vocab(with_added_tokens=True)
        size = len(vocab)
        if not 65536 < size <= m["vocab"] or set(vocab.values()) != set(range(size)):
            raise ValueError("Invalid Qwen tokenizer ID range")
        for i in (65536, size - 1):
            if tok.id_to_token(i) is None or tok.token_to_id(tok.id_to_token(i)) != i:
                raise ValueError("Narrow tokenizer vocabulary")
    shards = {}
    for entry in m["shards"]:
        key = entry["id"]
        if key in shards:
            raise ValueError("Duplicate shard")
        f = verify_file(root, entry)
        if f.stat().st_size != 4 * integer(entry["tokens"]) or not entry["tokens"]:
            raise ValueError("Shard size mismatch")
        shards[key] = np.memmap(f, dtype="<u4", mode="r")
    if len({e["sha256"] for e in m["shards"]}) != len(shards):
        raise ValueError("Duplicate shard bytes")
    if sum(map(len, shards.values())) != m["raw_tokens"]:
        raise ValueError("Inventory mismatch")
    return m, shards, tok


def boundaries(root, m, shards):
    hold = defaultdict(list)
    contract = json.loads(verify_file(root, m["holdouts"]).read_text())
    if (
        not isinstance(contract, dict)
        or contract.get("complete") is not True
        or not isinstance(contract.get("revision"), str)
        or not contract["revision"].strip()
        or not isinstance(contract.get("intervals"), list)
        or not isinstance(contract.get("unresolved_shards", []), list)
    ):
        raise ValueError("Need prior holdout provenance")
    for row in contract["intervals"]:
        if not isinstance(row, dict) or not {"shard", "start", "end", "split"} <= row.keys():
            raise ValueError("Invalid holdout interval")
        key = row["shard"]
        if not isinstance(key, str) or key not in shards:
            raise ValueError("Unknown holdout shard")
        a, b = integer(row["start"]), integer(row["end"])
        if row["split"] not in ("validation", "confirmation", "production") or not a < b <= len(
            shards[key]
        ):
            raise ValueError("Holdout bounds")
        hold[key].append((a, b))
    for key in contract.get("unresolved_shards", []):
        if not isinstance(key, str) or key not in shards:
            raise ValueError("Unknown unresolved shard")
        hold[key].append((0, len(shards[key])))
    return hold


def index_data(db, path, m, shards, tok, shuffle):
    import pyarrow.parquet as pq

    root = path.parent
    text_vocab = tok.get_vocab_size(with_added_tokens=True) if tok is not None else m["vocab"]
    hold = boundaries(root, m, shards)
    exclude = Exclusions(load_exclusions(verify_file(root, m["exclusions"])))
    db.executescript("""
    CREATE TABLE docs(doc TEXT PRIMARY KEY, grp TEXT, split TEXT, src TEXT, shard TEXT, start INTEGER,
        length INTEGER, masks TEXT, rank INTEGER, reason TEXT, content TEXT, task TEXT);
    CREATE TABLE pieces(split TEXT, win INTEGER, doc TEXT, pos INTEGER, n INTEGER,mask TEXT);
    CREATE TABLE batches(batch INTEGER PRIMARY KEY, targets INTEGER NOT NULL CHECK(targets>0));
    CREATE TABLE exposure(batch INTEGER, src TEXT, positions INTEGER, targets INTEGER,
        PRIMARY KEY(batch,src)) WITHOUT ROWID;
    CREATE TABLE excluded(grp TEXT PRIMARY KEY,reason TEXT);
    """)
    for record in pq.ParquetFile(verify_file(root, m["index"])).iter_batches(batch_size=2048):
        for row in record.to_pylist():
            doc, grp, split, src, key = [
                row[k] for k in ("document", "group", "split", "source", "shard")
            ]
            if any(not isinstance(k, str) or not k for k in (doc, grp, key)) or split not in SPLITS:
                raise ValueError("Invalid document or split")
            domain(src)
            a, n = integer(row["offset"]), integer(row["length"])
            b = a + n
            if n < 1 or b > len(shards[key]):
                raise ValueError("Index out of range")
            data = shards[key][a:b]
            if int(data.max()) >= text_vocab:
                raise ValueError("Text ID outside tokenizer vocabulary")
            masked = row["masked"]
            last = 0
            for left, right in masked:
                if not last <= integer(left) < integer(right) <= n:
                    raise ValueError("Invalid target masks")
                last = right
            reason = ""
            if any(a < end and begin < b for begin, end in hold.get(key, ())):
                reason = "prior_holdout"
            if tok and not reason:
                text = tok.decode(data.tolist(), skip_special_tokens=False)
                if exclude.matches(normalized(text), [normalized(text), problem_stem(text)]):
                    reason = "benchmark"
            task = row.get("task", "plain")
            if task not in ("plain", "span", "related", "math", "update"):
                raise ValueError("Unknown logical task")
            if reason:
                db.execute("INSERT OR IGNORE INTO excluded VALUES (?,?)", (grp, reason))
            db.execute(
                "INSERT INTO docs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    doc,
                    grp,
                    split,
                    src,
                    key,
                    a,
                    n,
                    json.dumps(masked),
                    seed("order", shuffle, doc),
                    reason,
                    hashlib.sha256(data).hexdigest(),
                    task,
                ),
            )
    db.executescript("""
      CREATE INDEX doc_span ON docs(shard,start);
      CREATE INDEX doc_order ON docs(split,rank,doc);
      CREATE INDEX doc_group ON docs(grp);
      CREATE INDEX doc_content ON docs(content);
      UPDATE docs SET reason=(SELECT reason FROM excluded WHERE excluded.grp=docs.grp) WHERE grp IN (SELECT grp FROM excluded);
    """)
    for key, x in shards.items():
        end = 0
        for start, n in db.execute(
            "SELECT start,length FROM docs WHERE shard=? ORDER BY start", (key,)
        ):
            if start != end:
                raise ValueError("Gap, overlap or shifted document boundary")
            end += n
        if end != len(x):
            raise ValueError("Incomplete shard index")
    for field in ("grp", "content"):
        if db.execute(
            f"SELECT {field} FROM docs GROUP BY {field} HAVING min(split)!=max(split) LIMIT 1"
        ).fetchone():
            raise ValueError("Duplicate across splits")
    if db.execute(
        "SELECT content FROM docs GROUP BY content HAVING min(grp)!=max(grp) LIMIT 1"
    ).fetchone():
        raise ValueError("Identical documents assigned distinct duplicate groups")
    db.execute(
        "UPDATE docs SET reason='duplicate' WHERE reason='' AND doc NOT IN (SELECT min(doc) FROM docs GROUP BY grp)"
    )
    db.commit()


def exposure_totals(sources):
    domains = defaultdict(Counter)
    for src, values in sources.items():
        domains[domain(src)].update(values)
    return dict(
        sources=dict(sources),
        domains=dict(domains),
        positions=sum(v["positions"] for v in sources.values()),
        targets=sum(v["targets"] for v in sources.values()),
    )


def require_scheduled_sources(totals):
    missing = sorted(src for src in MIX if totals["sources"].get(src, {}).get("targets", 0) <= 0)
    if missing:
        raise ValueError("No scored targets in scheduled batches for " + ", ".join(missing))


def replay(db, width, write):
    """Each row is an independent document or one explicitly linked logical record."""
    result = {}
    windows = batch_windows(width)
    batch = 0
    current = defaultdict(Counter)
    scheduled = defaultdict(Counter)
    proof = hashlib.sha256()

    def finish_batch():
        nonlocal batch
        active = sum(v["targets"] for v in current.values())
        if active <= 0:
            raise ValueError(f"No active targets in global batch {batch + 1}")
        if write:
            db.execute("INSERT INTO batches VALUES (?,?)", (batch, active))
            db.executemany(
                "INSERT INTO exposure VALUES (?,?,?,?)",
                ((batch, src, v["positions"], v["targets"]) for src, v in current.items()),
            )
        for src, values in current.items():
            scheduled[src].update(values)
        proof.update(active.to_bytes(8, "little"))
        current.clear()
        batch += 1

    for split in SPLITS:
        h = hashlib.sha256()
        count = pos = 0
        stats = defaultdict(Counter)
        tasks = Counter()
        for doc, src, n, mask, task in db.execute(
            "SELECT doc,src,length,masks,task FROM docs WHERE split=? AND reason='' ORDER BY rank,doc",
            (split,),
        ):
            offset = 0
            mask = json.loads(mask)
            if task != "plain" and n != width:
                raise ValueError("Linked examples require a full window")
            if task != "plain" and pos:
                count += 1
                pos = 0
            while offset < n:
                take = min(n - offset, width - pos)
                cuts = [
                    (max(1, a - offset), min(take, b - offset))
                    for a, b in mask
                    if max(1, a - offset) < min(take, b - offset)
                ]
                targets = take - 1 - sum(b - a for a, b in cuts)
                if task != "plain" and targets <= 0:
                    raise ValueError("Linked example has no active targets")
                if split == "train":
                    if count // windows != batch:
                        finish_batch()
                    current[src].update(positions=take, targets=targets)
                row = (split, count, doc, offset, take, json.dumps(cuts))
                h.update(bytes.fromhex(digest(row)))
                if write:
                    db.execute("INSERT INTO pieces VALUES (?,?,?,?,?,?)", row)
                stats[src].update(positions=take, targets=targets)
                tasks[task] += take
                offset += take
                pos += take
                if pos == width:
                    count += 1
                    pos = 0
        count += int(pos > 0)
        if split == "train" and count // windows > batch:
            finish_batch()
        totals = exposure_totals(stats)
        result[split] = dict(
            windows=count,
            padding=count * width - totals["positions"],
            **totals,
            tasks=dict(tasks),
            order=h.hexdigest(),
        )
        if split == "train":
            result[split].update(
                batch_windows=windows,
                batches=batch,
                batch_digest=proof.hexdigest(),
                scheduled=exposure_totals(scheduled),
                tail=exposure_totals(current),
            )
    return result


def pack(path, out, width=4096, shuffle=42):
    path, out = Path(path), Path(out)
    if width < 2 or out.exists():
        raise ValueError("Need a new output directory and positive context")
    m, shards, tok = inputs(path)
    if not m["fixture"] and width not in (4096, 16384, 65536, 131072, 262144, 524288, 1048576):
        raise ValueError("Unsupported H/L context")
    out.parent.mkdir(exist_ok=True, parents=True)
    stage = Path(tempfile.mkdtemp(dir=out.parent, prefix="." + out.name + ".staging-"))
    ledger = stage / "ledger.sqlite"
    db = sqlite3.connect(ledger)
    try:
        index_data(db, path, m, shards, tok, shuffle)
        results = replay(db, width, True)
        db.execute("CREATE INDEX window_index ON pieces(split,win)")
        db.execute("CREATE INDEX document_window ON pieces(doc,split,win)")
        db.commit()
        if replay(db, width, False) != results:
            raise ValueError("Non-deterministic replay")
        excluded = dict(
            db.execute("SELECT reason,sum(length) FROM docs WHERE reason!='' GROUP BY reason")
        )
    finally:
        db.close()
    if sum(r["positions"] for r in results.values()) + sum(excluded.values()) != m["raw_tokens"]:
        raise ValueError("Lost source positions")
    if not m["fixture"]:
        if set(results["train"]["sources"]) != set(MIX) or any(
            set(r["domains"]) != set(DOMAINS)
            or any(not totals["targets"] for totals in r["domains"].values())
            for r in results.values()
        ):
            raise ValueError("Missing domain, split or source")
        if width == 4096 and set(results["train"]["tasks"]) != {"plain"}:
            raise ValueError("Use independent documents for the pilot")
        if results["train"]["batches"]:
            require_scheduled_sources(results["train"]["scheduled"])
    # Reference the raw inputs by relative path so the tree can move together.
    report = dict(
        schema=SCHEMA,
        complete=True,
        source=identity(),
        raw=os.path.relpath(path.resolve(), out.resolve()),
        manifest=checksum(path),
        ledger=checksum(ledger),
        width=width,
        seed=shuffle,
        fixture=m["fixture"],
        vocab=m["vocab"],
        text_vocab=tok.get_vocab_size(with_added_tokens=True) if tok is not None else m["vocab"],
        excluded=excluded,
        splits=results,
        raw_tokens=m["raw_tokens"],
    )
    (stage / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    stage.rename(out)
    return report


class Corpus:
    def __init__(self, root):
        self.root = Path(root)
        file = self.root / "manifest.json"
        self.digest = checksum(file)
        report = self.report = json.loads(file.read_text())
        raw = self.root / report["raw"]
        ledger = self.root / "ledger.sqlite"
        if (
            report["complete"] is not True
            or report["schema"] != SCHEMA
            or report["source"] != identity()
            or checksum(raw) != report["manifest"]
            or checksum(ledger) != report["ledger"]
        ):
            raise ValueError("Unreleased, stale or altered H/L corpus")
        self.manifest, self.shards, self.tokenizer = inputs(raw)
        self.text_vocab = (
            self.tokenizer.get_vocab_size(with_added_tokens=True)
            if self.tokenizer is not None
            else self.manifest["vocab"]
        )
        if report.get("text_vocab") != self.text_vocab:
            raise ValueError("Changed tokenizer ID range")
        for name in ("holdouts", "exclusions", "index"):
            verify_file(raw.parent, self.manifest[name])
        if any(report[k] != self.manifest[k] for k in ("fixture", "vocab", "raw_tokens")):
            raise ValueError("Manifest mismatch")
        self.db = sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
        self.width = report["width"]
        # Every resume consumes a suffix of this same immutable, globally aligned schedule.
        train = report["splits"]["train"]
        windows = batch_windows(self.width)
        expected = train["windows"] // windows
        proof = hashlib.sha256()
        count = 0
        for batch, active in self.db.execute("SELECT batch,targets FROM batches ORDER BY batch"):
            if batch != count or active <= 0:
                raise ValueError("Missing or empty global batch")
            proof.update(active.to_bytes(8, "little"))
            count += 1
        if (
            train["batch_windows"] != windows
            or train["batches"] != count
            or count != expected
            or train["batch_digest"] != proof.hexdigest()
            or self.exposure(0, count) != train["scheduled"]
        ):
            raise ValueError("Inconsistent global batch proof")

    def exposure(self, start, stop):
        """Exact totals over complete global batches in [start, stop)."""
        if not 0 <= start <= stop <= self.report["splits"]["train"]["batches"]:
            raise ValueError("Invalid scheduled batch range")
        rows = self.db.execute(
            """SELECT src,sum(positions),sum(targets) FROM exposure
               WHERE batch>=? AND batch<? GROUP BY src""",
            (start, stop),
        )
        return exposure_totals({s: dict(positions=n, targets=t) for s, n, t in rows})

    def windows(self, split):
        return self.report["splits"][split]["windows"]

    def window(self, idx, split="train"):
        pieces = []
        for doc, off, n, mask, src, key, start, task in self.db.execute(
            """
        SELECT p.doc,p.pos,p.n,p.mask,d.src,d.shard,d.start,d.task FROM pieces p
        JOIN docs d ON d.doc=p.doc WHERE p.split=? AND win=? ORDER BY p.rowid""",
            (split, idx),
        ):
            ids = self.shards[key][start + off : start + off + n].astype("int64")
            active = np.ones(n, dtype=bool)
            active[0] = False
            for a, b in json.loads(mask):
                active[a:b] = False
            pieces.append(
                dict(document=doc, offset=off, ids=ids, active=active, source=src, task=task)
            )
        if not pieces:
            raise IndexError("Corpus exhausted")
        return pieces


def fixture(root, wide=False):
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path(root)
    root.mkdir(parents=True)
    rows = []
    tokens = []
    for split in SPLITS:
        for j in range(56 if split == "train" else 11):
            src = list(MIX)[j % 11]
            doc = f"{split}-{j}"
            offset = len(tokens)
            ids = np.random.default_rng(seed(doc)).integers(0, 101, 23 + j % 9).tolist()
            if wide:
                ids[:2] = [65536, 248319]
            tokens.extend(ids)
            rows.append(
                dict(
                    document=doc,
                    group=doc,
                    source=src,
                    split=split,
                    shard="s",
                    offset=offset,
                    length=len(ids),
                    masked=[[1, 3]] if src.startswith("qa_") else [],
                )
            )
    np.array(tokens, dtype="<u4").tofile(root / "tokens.u32")
    pq.write_table(pa.Table.from_pylist(rows), root / "index.parquet")
    (root / "holdouts.json").write_text(
        json.dumps(dict(revision="fixture", complete=True, intervals=[]))
    )
    (root / "exclude.txt").write_text("synthetic exclusion only")
    info = dict(
        schema=SCHEMA,
        dtype="<u4",
        special_tokens="as_stored",
        vocab=248320 if wide else 101,
        fixture=True,
        raw_tokens=len(tokens),
        index=describe(root / "index.parquet"),
        shards=[dict(describe(root / "tokens.u32"), id="s", tokens=len(tokens))],
        holdouts=describe(root / "holdouts.json"),
        exclusions=describe(root / "exclude.txt"),
    )
    file = root / "input.json"
    file.write_text(json.dumps(info, indent=2))
    return file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["inspect", "pack", "fixture"])
    p.add_argument("--manifest", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--wide", action="store_true")
    a = p.parse_args()
    if a.mode == "fixture":
        print(fixture(a.out, a.wide))
    elif a.mode == "inspect":
        if a.manifest.is_dir():
            print(json.dumps(Corpus(a.manifest).report, indent=2))
        else:
            m, x, tok = inputs(a.manifest)
            for key in ("index", "holdouts", "exclusions"):
                verify_file(a.manifest.parent, m[key])
            print(
                json.dumps(
                    dict(
                        shards=len(x),
                        raw_tokens=m["raw_tokens"],
                        released=False,
                        vocab=m["vocab"],
                        text_vocab=tok.get_vocab_size(with_added_tokens=True)
                        if tok is not None
                        else m["vocab"],
                    )
                )
            )
    else:
        print(json.dumps(pack(a.manifest, a.out, a.context, a.seed), indent=2))


if __name__ == "__main__":
    main()
