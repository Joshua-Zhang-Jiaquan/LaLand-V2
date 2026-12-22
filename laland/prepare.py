"""Resumable quota-driven Nex-N3 preparation for the 30B schedule."""

import argparse
import json
import math
import os
import sqlite3
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from tokenizers import Tokenizer

from .config import recipe
from .curation import POLICY_VERSION, load_exclusions
from .data import (
    MIX,
    REVISION,
    checksum,
    digest,
    encode,
    export_store,
    inputs,
    inspect_rows,
    records,
    stage,
    train_tokenizer,
)

BPE_BYTES = 2**31
INSPECT = 10000


def requirements(training, reserve):
    """One frozen store for the planned schedule and every context fallback."""
    targets = {
        s: {"all": math.ceil(q * (1 + reserve))}
        for s, q in training["data"]["quota_tokens"].items()
    }
    cumulative = Counter()
    for part in training["schedule"]:
        cumulative.update(part["quota_tokens"])
        length = max(map(int, part["updates_by_sequence_length"]))
        for src, n in cumulative.items():
            if n and src.startswith("qa_"):
                # The 64K fallback must finish D and E with the same tokenizer
                # and corpus as A-C. Longer records cannot pay this debt.
                needed = math.ceil(n * (1 + reserve))
                targets[src][str(length)] = needed
                targets[src][str(min(length, 65536))] = needed
    return targets


class Progress:
    """The same SQLite transaction owns admitted families, cursors and token counts."""

    def __init__(self, db, identity, targets, byte_budget=BPE_BYTES, min_heldout=100):
        self.targets = targets
        self.byte_budget = byte_budget
        self.min_heldout = min_heldout
        self.identity = identity
        self.tokenizer = None
        db.execute("CREATE TABLE IF NOT EXISTS progress(pk INTEGER PRIMARY KEY, state TEXT)")
        row = db.execute("SELECT state FROM progress WHERE pk=1").fetchone()
        self.initialized = bool(row)
        state = json.loads(row[0]) if row else {}
        if row and state["identity"] != identity:
            raise ValueError(
                "Staging source, revision, exclusions or recipe changed. Use a new work directory."
            )
        self.stats = Counter(state.get("stats", {}))
        self.cursor = state.get("cursor", {})
        self.volumes = {s: Counter(state.get("volumes", {}).get(s, {})) for s in targets}
        self.tokenizer_sha = state.get("tokenizer_sha")
        self.fitted = state.get("fitted", {})

    def full(self, src):
        if self.tokenizer is None:
            return self.volumes[src]["bytes"] >= self.byte_budget * MIX[src] // 100
        if src in ("en_cc", "zh_cc") and any(
            self.volumes[src][split] < self.min_heldout for split in ("val", "test")
        ):
            return False
        return all(self.volumes[src][k] >= n for k, n in self.targets[src].items())

    def require_full(self):
        missing = [src for src in self.targets if not self.full(src)]
        if missing:
            raise ValueError(
                f"Source inventory exhausted before reaching targets: {missing}. Inspect staging counts."
            )

    def accept(self, src, split, parts):
        counts = self.volumes[src]
        if self.tokenizer is None:
            if split == "train":
                counts["bytes"] += sum(len(x.encode()) for x, _ in parts if isinstance(x, str))
            return True
        try:
            ids, mask = encode(self.tokenizer, parts)
        except ValueError:
            return False
        if not any(mask[1:]):
            return False
        if split != "train":
            counts[split] += 1
        else:
            for limit in self.targets[src]:
                if limit == "all" or len(ids) <= int(limit):
                    counts[limit] += len(ids)
        return True

    def save(self, db):
        payload = dict(
            identity=self.identity,
            stats=self.stats,
            cursor=self.cursor,
            volumes=self.volumes,
            tokenizer_sha=self.tokenizer_sha,
            fitted=self.fitted,
        )
        db.execute("INSERT OR REPLACE INTO progress VALUES (1,?)", (json.dumps(payload),))
        db.commit()

    def freeze(self, db, path, vocab):
        if self.tokenizer_sha:
            if checksum(path) != self.tokenizer_sha:
                raise ValueError("Frozen tokenizer checksum changed")
            self.tokenizer = Tokenizer.from_file(str(path))
            return
        self.require_full()
        self.tokenizer, self.fitted = train_tokenizer(db, self.byte_budget, vocab)
        self.tokenizer.save(str(path))
        self.tokenizer_sha = checksum(path)
        # Count the exact usable supply already staged during fitting.
        for src in self.targets:
            for split in ("train", "val", "test"):
                for _, _, parts in records(db, src, split):
                    self.accept(src, split, parts)
        self.save(db)


def check_inspection(summary, minimum=INSPECT):
    for src in MIX:
        info = summary.get(src, {})
        if (
            info.get("records", 0) < minimum
            or info.get("shards", 0) < 2
            or not info.get("characters")
        ):
            raise ValueError(f"Inadequate multi-shard inspection for {src}")


def prepare(local, out, exclude, reserve=0.1):
    if not 0 <= reserve <= 1:
        raise ValueError("Supply reserve must be between 0 and 1")
    if out.exists():
        raise FileExistsError(f"Choose an unused output directory: {out}")
    work = out.parent / (out.name + ".staging")
    work.mkdir(parents=True, exist_ok=True, mode=0o700)
    exclusions = load_exclusions(exclude)
    c = recipe()
    training = c["training"]
    seed = training["seed"]
    targets = requirements(training, reserve)
    identity = dict(
        revision=REVISION,
        targets=targets,
        policy=POLICY_VERSION,
        recipe=digest(json.dumps(c, sort_keys=True)),
        exclusion_digest=digest(json.dumps(exclusions)),
        reserve=reserve,
        local=str(local.resolve()) if local else None,
    )
    if local:
        paths = sorted(
            p for s in MIX for p in [*local.glob(f"{s}.jsonl"), *local.glob(f"{s}/*.parquet")]
        )
        identity["files"] = digest(
            json.dumps(
                [(str(p.relative_to(local)), p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
            )
        )
    db = sqlite3.connect(work / "raw.sqlite", check_same_thread=False)
    progress = Progress(db, identity, targets)
    schema_path = work / "inspection.json"
    if schema_path.exists():
        cached = json.loads(schema_path.read_text())
        if cached["identity"] != identity:
            raise ValueError("Inputs differ from saved schema inspection")
        schema = cached["sources"]
    else:
        schema = inspect_rows(inputs(local, REVISION, INSPECT, seed, True))
        tmp = schema_path.with_suffix(".part")
        tmp.write_text(json.dumps(dict(identity=identity, sources=schema), indent=2))
        tmp.replace(schema_path)
    check_inspection(schema)

    def collect():
        rows = inputs(local, REVISION, None, seed, stream=True, progress=progress)
        stage(db, rows, seed, exclusions, False, progress=progress)
        progress.require_full()

    if not progress.tokenizer_sha:
        print("Staging the stratified training sample", flush=True)
        collect()
    progress.freeze(db, work / "tokenizer.json", c["backbone"]["vocab"])
    print("Collecting train-only positions by source and intact QA length", flush=True)
    collect()
    print("Exporting the shuffled token store", flush=True)
    with TemporaryDirectory(dir=work) as tmp:
        directory = Path(tmp) / "data"
        directory.mkdir()
        manifest = export_store(
            db,
            directory,
            progress.tokenizer,
            progress.stats,
            REVISION,
            exclusions,
            seed,
            False,
            BPE_BYTES,
            progress.fitted,
            schema,
        )
        if manifest["sha256"]["tokenizer.json"] != progress.tokenizer_sha:
            raise ValueError("Tokenizer serialization drift")
        for src, targets in progress.targets.items():
            profile = manifest["profile"][src + ".train"]
            for limit, n in targets.items():
                if (
                    profile["tokens"]
                    - profile["mass_above"].get(int(limit) if limit != "all" else 0, 0)
                    < n
                ):
                    raise ValueError(f"Final export insufficient for {src} at {limit}")
        directory.rename(out)
    print(out / "manifest.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--local", type=Path, help="local export of the pinned revision, otherwise stream the Hub"
    )
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument(
        "--exclude", required=True, type=Path, help="combined evaluation stems or JSONL"
    )
    cli.add_argument(
        "--reserve",
        type=float,
        default=0.1,
        help="fraction of additional usable positions per source",
    )
    args = cli.parse_args()
    os.umask(0o077)
    prepare(args.local, args.out, args.exclude, args.reserve)
