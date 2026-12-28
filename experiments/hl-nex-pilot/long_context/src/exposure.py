"""Audit effective supervision, including the per-update DDP denominator."""

import json, sys
from pathlib import Path
from collections import Counter
from statistics import mean
import pyarrow.parquet as pq
from laland.hl_config import seed
from sample import N, require, read


def exposure(root):
    table = pq.read_table(
        root / "raw/index.parquet", filters=[("split", "=", "train")], use_threads=False
    )
    rows = sorted(
        table.to_pylist(), key=lambda r: (seed("order", 42, r["document"]), r["document"])
    )
    require(len(rows) == 4096, "missing rows")
    labels = Counter()
    tasks = Counter()
    fractions = []
    sources = Counter()
    by_task = Counter()
    for i in range(0, 4096, 32):
        batch = Counter()
        for r in rows[i : i + 32]:
            n = N - 1 - sum(b - max(a, 1) for a, b in r["masked"])
            require(n > 0, "unscored example")
            batch[r["task"]] += n
            labels[r["source"]] += n
            sources[r["source"]] += 1
            tasks[r["task"]] += 1
        by_task.update(batch)
        fractions.append(1 - batch["plain"] / sum(batch.values()))
    require(sources == read(root / "selected/release.json")["counts"], "source counts")
    require(
        tasks == dict(plain=3072, span=410, related=256, math=205, update=153), "task inventory"
    )
    return dict(
        tasks=dict(tasks),
        active_by_task=dict(by_task),
        active_by_source=dict(labels),
        linked_labels=sum(labels.values()) - by_task["plain"],
        total_labels=sum(labels.values()),
        mean_update_linked_fraction=mean(fractions),
        min_update_linked_fraction=min(fractions),
        max_update_linked_fraction=max(fractions),
        no_linked_updates=fractions.count(0),
    )


if __name__ == "__main__":
    print(json.dumps(exposure(Path.cwd()), indent=2))
