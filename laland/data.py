"""Build a deduplicated, shuffled, random-access store from Nex-N3 train shards."""

import argparse
import csv
import json
import random
import re
import sqlite3
import zlib
from collections import Counter
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .config import recipe
from .curation import POLICY_VERSION, Exclusions, load_exclusions, normalized, problem_stem

REVISION = "752b566eeaf60d94b133d604c6619d28f1e7cb1d"
DATA = recipe()["training"]["data"]
MIX = DATA["mix_percent"]
SPECIAL = "doc eos system user assistant reasoning answer passage query gap latest tool".split()
MARK = {name: i for i, name in enumerate(SPECIAL)}


def digest(s):
    return sha256(s.encode()).hexdigest()


def checksum(path):
    with path.open("rb") as f:
        h = sha256()
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def spans(source, row):
    """Yield explicit control IDs or unmodified text and whether it can be a target."""
    if source not in MIX:
        raise ValueError("unknown source")
    yield MARK["doc"], False
    if not source.startswith("qa_"):
        text = row.get("text") or row.get("content")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("missing text")
        yield text, True
        yield MARK["eos"], True
        return
    messages = row.get("messages")
    if not messages and isinstance(row.get("text"), str):
        text = row["text"]
        pattern = r"<\|im_start\|>(system|user|assistant|tool)\n(.*?)<\|im_end\|>\s*"
        if not re.sub(pattern, "", text, flags=re.S).strip():
            messages = [
                dict(role=role, content=value) for role, value in re.findall(pattern, text, re.S)
            ]
        if not messages:
            # Nex-N3 wraps single-turn pairs in two distinct line-delimited formats.
            for prompt, reply in (("Question", "Answer"), ("input", "output")):
                if not text.startswith(prompt + ":"):
                    continue
                qas = re.split(rf"(?m)^[ \t]*{reply}:[ \t]*", text)
                if len(qas) == 2 and len(re.findall(rf"(?m)^[ \t]*{prompt}:", text)) == 1:
                    messages = [
                        dict(role="user", content=qas[0][len(prompt) + 1 :].strip()),
                        dict(role="assistant", content=qas[1].strip()),
                    ]
                break
    if not messages:
        prompt = row.get("question") or row.get("prompt")
        answer = row.get("answer") or row.get("response")
        if not prompt or not answer:
            raise ValueError("ambiguous QA boundary")
        messages = [
            dict(role="user", content=prompt),
            dict(role="assistant", content=answer, reasoning_content=row.get("reasoning_content")),
        ]
    prompt = answered = False
    for msg in messages:
        role = msg["role"]
        text = msg.get("content")
        if (
            role not in ("system", "user", "assistant", "tool")
            or not isinstance(text, str)
            or not text.strip()
        ):
            raise ValueError("bad role or content")
        yield MARK[role], False
        if role == "assistant":
            if not prompt:
                raise ValueError("missing question")
            reason = msg.get("reasoning_content")
            if reason:
                if not isinstance(reason, str):
                    raise ValueError("bad reasoning")
                yield MARK["reasoning"], False
                yield reason, True
            yield MARK["answer"], False
            answered = True
        elif role == "user":
            prompt = True
        yield text, role == "assistant"
    if not answered:
        raise ValueError("missing answer")
    yield MARK["eos"], False


def encode(tok, parts):
    ids, mask = [], []
    for part, active in parts:
        codes = [part] if isinstance(part, int) else tok.encode(part, add_special_tokens=False).ids
        if not isinstance(part, int) and any(i < len(SPECIAL) for i in codes):
            raise ValueError("reserved control in payload")
        ids.extend(codes)
        mask.extend([active] * len(codes))
    return ids, mask


def fit(texts, vocab):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(
        texts,
        trainers.BpeTrainer(
            vocab_size=vocab,
            show_progress=False,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=[f"<|{k}|>" for k in SPECIAL],
        ),
    )
    if tok.get_vocab_size() != vocab:
        raise ValueError("insufficient text to fit requested vocabulary")
    return tok


def inputs(
    root, revision, limit, seed, inspect=False, *, stream=False, web_limit=None, progress=None
):
    """Use a pinned revision and deterministic shard order. Stream Parquet batches."""
    if root is None:
        from huggingface_hub import HfApi, HfFileSystem, hf_hub_download

        fs = HfFileSystem(token=True)

        api = HfApi()
        api.auth_check(DATA["repo"], repo_type="dataset")
        files = api.list_repo_files(DATA["repo"], repo_type="dataset", revision=revision)
    default_limit = limit
    for src in progress.targets if progress else MIX:
        if progress and progress.full(src):
            continue
        limit = web_limit if web_limit and src.endswith("_cc") else default_limit
        if root is None:
            paths = sorted(
                f for f in files if f.startswith(f"data/{src}/") and f.endswith(".parquet")
            )
        else:
            paths = sorted([*root.glob(f"{src}.jsonl"), *root.glob(f"{src}/*.parquet")])
        rng = random.Random(f"{seed}:{src}")
        rng.shuffle(paths)
        count = 0
        portion = (
            (limit + min(len(paths), 4) - 1) // min(len(paths), 4)
            if inspect and limit and paths
            else None
        )
        resume = progress.cursor.get(src) if progress else None
        if resume:
            shard, offset = resume.rsplit(":", 1)
            names = [f"{src}/{Path(name).name}" for name in paths]
            paths = paths[names.index(shard) :]
        for name in paths:
            if progress and progress.full(src):
                break
            if limit and count >= limit:
                break
            if root is not None:
                rows = read_file(name)
            elif stream or limit:
                rows = remote_rows(fs, name, revision)
            else:
                path = Path(
                    hf_hub_download(DATA["repo"], name, repo_type="dataset", revision=revision)
                )
                rows = read_file(path)
            with closing(rows):
                for i, row in enumerate(rows):
                    if resume and i <= int(offset):
                        continue
                    yield src, f"{src}/{Path(name).name}:{i}", row
                    if progress and progress.full(src):
                        break
                    count += 1
                    if (limit and count >= limit) or (portion and i + 1 >= portion):
                        break
            resume = None


def remote_rows(fs, name, revision):
    with fs.open(f"datasets/{DATA['repo']}@{revision}/{name}", "rb", block_size=65536) as f:
        yield from read_parquet(f)


def read_parquet(handle):
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(handle).iter_batches(batch_size=512):
        yield from batch.to_pylist()


def read_file(path):
    if path.suffix == ".parquet":
        yield from read_parquet(path)
    else:
        with path.open() as f:
            for line in f:
                yield json.loads(line)


def signatures(text):
    # Bottom-shingle fingerprint for near-copy candidates. Verify with Jaccard.
    sample = normalized(text)
    shingles = {digest(sample[i : i + 24])[:16] for i in range(0, len(sample) - 23, 4)}
    return sorted(shingles)[:64]


def stage(db, rows, seed, exclude, fixture, progress=None):
    if progress is None or not progress.initialized:
        db.executescript("""
    BEGIN;
    CREATE TABLE raw(family TEXT PRIMARY KEY, src TEXT, split TEXT, provenance TEXT, parts TEXT, ordering TEXT);
    CREATE INDEX stratified ON raw(split,src,ordering);
    CREATE TABLE seen(hash TEXT PRIMARY KEY);
    CREATE TABLE near(band TEXT, signature TEXT);
    CREATE INDEX candidates ON near(band);
    """)
    stats = progress.stats if progress else Counter()

    exclude = tuple(x for x in exclude if x.strip())
    blocked = Exclusions(exclude)

    def duplicate(text, keys):
        hashes = [digest(key) for key in keys]
        params = ",".join("?" for _ in hashes)
        if db.execute(f"SELECT 1 FROM seen WHERE hash IN ({params})", hashes).fetchone():
            return True
        # Index whole records and canonical stems. Explicit metadata must not mask
        # a shared question across levels, different URLs or generated answers.
        fingerprints = []
        for value in dict.fromkeys([text, keys[0]]):
            sig = signatures(value)
            if len(sig) < 12:
                continue
            bands = sig[:3]
            a = set(sig)
            for (other,) in db.execute("SELECT signature FROM near WHERE band IN (?,?,?)", bands):
                b = set(json.loads(other))
                if len(a & b) >= 0.8 * len(a | b):
                    return True
            fingerprints.extend((band, json.dumps(sig)) for band in bands)
        db.executemany("INSERT INTO near VALUES (?,?)", fingerprints)
        db.executemany("INSERT OR IGNORE INTO seen VALUES (?)", [(h,) for h in hashes])
        return False

    if progress is None or not progress.initialized:
        for item in exclude:
            duplicate(normalized(item), [problem_stem(item), normalized(item)])
        if progress:
            progress.initialized = True
            progress.save(db)
    for i, (src, ref, row) in enumerate(rows):
        if progress:
            if i and i % 2048 == 0:
                progress.save(db)
            progress.cursor[src] = ref
        try:
            parts = list(spans(src, row))
        except (TypeError, ValueError, AttributeError, KeyError):
            stats[src + ".quarantined"] += 1
            continue
        text = "\n".join(x for x, _ in parts if isinstance(x, str))
        question = next(
            (parts[j + 1][0] for j, (x, _) in enumerate(parts) if x == MARK["user"]), None
        )
        url = str(row.get("url") or "").split("?")[0].rstrip("/")
        raw = normalized(text)
        prompts = [row.get("problem"), row.get("question"), question]
        if src.startswith("math_"):
            prompts.append(text)
        stems = [problem_stem(q) for q in prompts if isinstance(q, str) and q.strip()]
        keys = list(
            dict.fromkeys(
                k
                for k in [*stems, normalized(str(row.get("family") or "")), normalized(url), raw]
                if k
            )
        )
        if not keys:
            stats[src + ".quarantined"] += 1
            continue
        if blocked.matches(raw, keys):
            stats[src + ".excluded"] += 1
            continue
        if duplicate(raw, keys):
            stats[src + ".duplicates"] += 1
            continue
        key = digest(keys[0])
        bucket = int(key[:12], 16) % 1000
        split = {0: "val", 1: "test"}.get(bucket, "train")
        if fixture:
            split = row.get("split", "train")
        payload = json.dumps(parts, ensure_ascii=False)
        if progress:
            if not progress.accept(src, split, parts):
                stats[src + ".quarantined"] += 1
                continue
            payload = zlib.compress(payload.encode(), level=1)
        db.execute(
            "INSERT INTO raw VALUES(?,?,?,?,?,?)",
            (key, src, split, ref, payload, digest(f"{seed}/{key}")),
        )
        stats[src + "." + split] += 1
        if not progress and i % 10000 == 0:
            db.commit()
    if progress:
        progress.save(db)
    db.commit()
    return stats


def build(out, rows, revision, *, size="1b", sample_bytes=2**31, exclude=(), fixture=False):
    out.mkdir(parents=True, exist_ok=True)
    exclude = tuple(exclude)
    cfg = recipe(size)
    seed = cfg["training"]["seed"]
    db = sqlite3.connect(out / "raw.sqlite", check_same_thread=False)
    stats = stage(db, rows, seed, exclude, fixture)

    tok, fitted = train_tokenizer(db, sample_bytes, cfg["backbone"]["vocab"])
    return export_store(db, out, tok, stats, revision, exclude, seed, fixture, sample_bytes, fitted)


def records(db, src, split):
    for key, ref, parts in db.execute(
        "SELECT family,provenance,parts FROM raw WHERE split=? AND src=? ORDER BY ordering",
        (split, src),
    ):
        if isinstance(parts, bytes):
            parts = zlib.decompress(parts)
        yield key, ref, json.loads(parts)


def train_tokenizer(db, sample_bytes, vocab):
    fitted = Counter()

    def sample():
        for src, weight in MIX.items():
            left = sample_bytes * weight // 100
            for _, _, parts in records(db, src, "train"):
                for x, _ in parts:
                    if isinstance(x, str):
                        yield x
                        size_bytes = len(x.encode())
                        fitted[src] += size_bytes
                        left -= size_bytes
                if left <= 0:
                    break

    tok = fit(sample(), vocab)
    return tok, fitted


def export_store(
    db, out, tok, stats, revision, exclude, seed, fixture, sample_bytes, fitted, inspection=None
):
    tok.save(str(out / "tokenizer.json"))
    store = sqlite3.connect(out / "index.sqlite")
    store.execute(
        "CREATE TABLE docs(src TEXT, split TEXT, idx INTEGER, pos INTEGER, n INTEGER, mask_pos INTEGER, family TEXT, provenance TEXT, PRIMARY KEY (src,split,idx)) WITHOUT ROWID"
    )
    inventory = {}
    profile = {}
    with (out / "ids.bin").open("wb") as ids, (out / "masks.bin").open("wb") as masks:
        for src in MIX:
            for split in ("train", "val", "test"):
                lengths = Counter()
                metrics = Counter()
                active = total = count = 0
                for key, ref, parts in records(db, src, split):
                    try:
                        x, m = encode(tok, parts)
                    except ValueError:
                        stats[src + ".quarantined"] += 1
                        continue
                    if count < 128:
                        for value, _ in parts:
                            if isinstance(value, str):
                                codes = tok.encode(value).ids
                                if tok.decode(codes) != value:
                                    raise ValueError(f"Tokenizer roundtrip failed on {ref}")
                                metrics["bytes"] += len(value.encode())
                                metrics["tokens"] += len(codes)
                                metrics["han"] += len(re.findall(r"[\u4e00-\u9fff]", value))
                                for formula in re.findall(r"\$([^$\n]{1,256})\$", value)[:32]:
                                    metrics["formulas"] += 1
                                    metrics["formula_tokens"] += len(tok.encode(formula).ids)
                    store.execute(
                        "INSERT INTO docs VALUES(?,?,?,?,?,?,?,?)",
                        (src, split, count, ids.tell() // 2, len(x), masks.tell(), key, ref),
                    )
                    ids.write(np.asarray(x, dtype="<u2").tobytes())
                    masks.write(np.packbits(m).tobytes())
                    lengths[len(x)] += 1
                    active += sum(m)
                    total += len(x)
                    count += 1
                if split == "train":
                    inventory[src] = total
                if count:
                    sizes = sorted(lengths)
                    cdf = np.cumsum([lengths[n] for n in sizes])
                    profile[src + "." + split] = dict(
                        tokens=total,
                        tokenizer_probe=dict(metrics, records=min(128, count), roundtrip=True),
                        loss_tokens=active,
                        records=count,
                        percentiles={
                            p: sizes[np.searchsorted(cdf, count * p / 100)]
                            for p in [50, 90, 95, 99, 100]
                        },
                        mass_above={
                            k: sum(n * freq for n, freq in lengths.items() if n > k)
                            for k in [4096, 16384, 65536, 131072, 262144, 524288, 1048576]
                        },
                    )
                store.commit()
    db.close()
    store.close()
    with (out / "inventory.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["config_name", "usable_tokens"])
        w.writerows(inventory.items())
    files = {
        name: checksum(out / name)
        for name in ["ids.bin", "masks.bin", "index.sqlite", "tokenizer.json"]
    }
    manifest = dict(
        revision=revision,
        curation_version=POLICY_VERSION,
        inspection=inspection,
        exclusion_count=len(exclude),
        tokenizer_sample_bytes=sample_bytes,
        tokenizer_bytes_by_source=dict(fitted),
        exclusion_digest=digest(json.dumps(list(exclude))),
        seed=seed,
        fixture=fixture,
        vocab=tok.get_vocab_size(),
        sha256=files,
        stats=stats,
        profile=profile,
    )
    temp = out / "manifest.part"
    temp.write_text(json.dumps(manifest, indent=2))
    temp.replace(out / "manifest.json")
    return manifest


class Corpus:
    def __init__(self, path, verify=False):
        self.root = Path(path)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        for name, digest_ in self.manifest["sha256"].items():
            if (verify or name == "tokenizer.json") and checksum(self.root / name) != digest_:
                raise ValueError(f"checksum mismatch: {name}")
        self.tok = Tokenizer.from_file(str(self.root / "tokenizer.json"))
        self.db = sqlite3.connect(f"file:{self.root}/index.sqlite?mode=ro", uri=True)
        self.ids = np.memmap(self.root / "ids.bin", "<u2", "r")
        self.masks = np.memmap(self.root / "masks.bin", "u1", "r")

    def get(self, src, split, i):
        row = self.db.execute(
            "SELECT pos,n,mask_pos,family,provenance FROM docs WHERE src=? AND split=? AND idx=?",
            (src, split, i),
        ).fetchone()
        if row is None:
            return None
        p, n, m, family, ref = row
        return dict(
            src=src,
            ref=ref,
            family=family,
            ids=self.ids[p : p + n].tolist(),
            mask=np.unpackbits(self.masks[m : m + (n + 7) // 8], count=n).astype(bool).tolist(),
        )


def inspect_rows(rows):
    stats = {src: Counter() for src in MIX}
    shards = {src: set() for src in MIX}
    for src, ref, row in rows:
        counts = stats[src]
        shards[src].add(ref.rsplit(":", 1)[0])
        counts["shards"] = len(shards[src])
        counts["records"] += 1
        for k, v in row.items():
            counts[f"{k}.{type(v).__name__}"] += 1
        try:
            parts = list(spans(src, row))
        except (KeyError, TypeError, AttributeError, ValueError):
            counts["quarantined"] += 1
            continue
        for x, _ in parts:
            if isinstance(x, int):
                counts[f"control.{SPECIAL[x]}"] += 1
            else:
                counts["characters"] += len(x)
                counts["han"] += len(re.findall(r"[\u4e00-\u9fff]", x))
    return stats


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--local", type=Path, help="Nex-N3 exports, otherwise fetch pinned Hub shards")
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--revision", default=REVISION)
    cli.add_argument(
        "--exclude", type=Path, help="evaluation texts or question stems, one per line"
    )
    cli.add_argument(
        "--stream",
        action="store_true",
        help="read remote Parquet ranges without a local shard cache",
    )
    cli.add_argument(
        "--sample-mib", type=int, default=2048, help="training text budget for fitting BPE"
    )
    cli.add_argument(
        "--web-limit", type=int, help="override --limit for English and Chinese web data"
    )
    cli.add_argument("--limit", type=int, help="maximum raw records per source")
    cli.add_argument(
        "--inspect", action="store_true", help="only audit schema and mask eligibility"
    )
    args = cli.parse_args()
    if not re.fullmatch("[a-f0-9]{40}", args.revision):
        cli.error("provide a full revision ID")
    if any(x is not None and x < 1 for x in (args.limit, args.web_limit, args.sample_mib)):
        cli.error("sample sizes must be positive")
    if args.inspect and not args.limit:
        args.limit = 10000
    rows = inputs(
        args.local,
        args.revision,
        args.limit,
        recipe()["training"]["seed"],
        args.inspect,
        stream=args.stream,
        web_limit=args.web_limit,
    )
    if args.inspect:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "schema.json").write_text(json.dumps(inspect_rows(rows), indent=2))
        raise SystemExit
    excluded = load_exclusions(args.exclude) if args.exclude else []
    print(
        build(
            args.out, rows, args.revision, exclude=excluded, sample_bytes=args.sample_mib * 2**20
        )["stats"]
    )
