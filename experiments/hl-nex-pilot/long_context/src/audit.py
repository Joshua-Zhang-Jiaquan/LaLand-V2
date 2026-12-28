"""Pack and qualify a private 16K store against the unchanged trainer."""

from collections import Counter
from copy import deepcopy
import json, sys
from pathlib import Path
from types import SimpleNamespace
from laland.hl_data import pack, Corpus
from laland.hl_config import digest
from laland.hl_context import extension
from laland.data import checksum
from sample import read, require, N


def audit(root, arms):
    raw = root / "raw"
    store = root / "store"
    if not store.exists():
        pack(raw / "input.json", store, N, 42)
    data = Corpus(store)
    require(data.report["manifest"] == checksum(raw / "input.json"), "changed input")
    totals = data.report["splits"]["train"]
    require(
        totals["windows"] == 4096
        and totals["positions"] == 4096 * N
        and totals["padding"] == 0
        and not data.report["excluded"],
        "bad packing",
    )
    samples = root / "selected"
    require(
        checksum(samples / "records.jsonl") == read(samples / "release.json")["records"],
        "source list",
    )
    path_splits = {}
    seen = set()
    groups = set()
    for line in (samples / "records.jsonl").read_text().splitlines():
        r = json.loads(line)
        for it in r["items"]:
            require(path_splits.setdefault(it["path"], r["split"]) == r["split"], "shared shard")
            require(it["hash"] not in seen and it["doc"] not in groups, "member reuse")
            seen.add(it["hash"])
            groups.add(it["doc"])
    expected = {}
    for line in (raw / "links.jsonl").read_text().splitlines():
        rec = json.loads(line)
        require(len(rec["links"]) == 16 and rec["slot"] not in expected, "query count")
        expected[rec["slot"]] = rec
    active = Counter()
    minimum = N
    sql = """SELECT d.start,d.task,p.mask FROM docs d JOIN pieces p ON p.doc=d.doc WHERE p.split='train' ORDER BY p.win"""
    for start, task, mask in data.db.execute(sql):
        require(start % N == 0, "misaligned window")
        rec = expected.pop(start // N, None)
        require((rec is None) == (task == "plain"), "missing annotations")
        labels = N - 1 - sum(b - a for a, b in json.loads(mask))
        if rec:
            require(rec["task"] == task, "wrong task")
            cursor = 1
            expected_mask = []
            for ann in rec["links"]:
                a, b = ann["answer"]
                gap = ann["query_start"] - max(ann["evidence"])
                require(4096 < gap and cursor < a < b <= N and (a - 1) % 8 == 0, "invalid query")
                minimum = min(minimum, gap)
                expected_mask.append([cursor, a])
                cursor = b
            if cursor < N:
                expected_mask.append([cursor, N])
            require(expected_mask == json.loads(mask), "bad label exposure")
        active[task] += labels
    require(not expected and sum(active.values()) == totals["targets"], "missed or extra labels")
    report = dict(
        width=N,
        train_windows=4096,
        linked_queries=16384,
        positions=4096 * N,
        linked_positions=1024 * N,
        active_by_task=dict(active),
        linked_fraction=1 - active["plain"] / sum(active.values()),
        source_windows=read(samples / "release.json")["counts"],
        min_query_to_page_start=minimum,
        train_store_digest=data.digest,
        linked_schedule_sha256=checksum(raw / "links.jsonl"),
        parents={},
    )
    print("coverage verified", json.dumps(active), flush=True)
    for arm in arms:
        path = root.parent / "hl-round2" / "a01" / arm / "train"
        run = deepcopy(read(path / "run.json"))
        run["config"].update(context=N, windows=32)
        run["data"] = data.digest
        proof = extension(
            SimpleNamespace(parent=path / "step-00001250", extension=root / "extension.json"),
            data,
            run,
        )
        require(
            proof["parent"] == read(path / "summary.json")["checkpoint"]
            and proof["limit"] == 1378
            and proof["decision"] == "passed",
            "parent mismatch",
        )
        p = proof["proofs"]["16384"]
        require(not any(p["shortfalls"].values()), "missing tasks")
        report["parents"][arm] = dict(
            checkpoint=proof["parent"], last_step=proof["limit"], proof=digest(proof)
        )
        print("verified", arm, flush=True)
    with (root / ("audit-" + arms + ".json")).open("x") as file:
        json.dump(report, file, indent=2)


if __name__ == "__main__":
    audit(Path.cwd(), sys.argv[1])
