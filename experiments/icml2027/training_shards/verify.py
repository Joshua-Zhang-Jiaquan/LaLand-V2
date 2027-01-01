"""Cross-check additional length counts using filtered Arrow chunks."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import json

from .study import HERE, DESIGN, CEILING, PUBLISHED, need, roster

PIN = "34e7ac968839bca0115ed105fb8b7926dc32c936d8ed44fda706eaad407e7567"


def summary():
    raw = (HERE / "aggregate.json").read_bytes()
    need(sha256(raw).hexdigest() == PIN)
    s = json.loads(raw)
    need(
        s["protocol"] == DESIGN
        and s["history"] == CEILING
        and s["inventory"] == PUBLISHED
    )
    return s


def verify(pilot):
    from parent_lengths import PROVENANCE, INDEX, key, groups_for
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    state = summary()
    manifest = pilot.parent / "hl-pilot-fe920d6/raw/provenance.json"
    need(key(manifest) == PROVENANCE)
    ref = json.loads(manifest.read_bytes())
    db = Path(ref["stage"])
    need(db.is_absolute() and key(db) == ref["index_digest"] == INDEX)
    origins, _ = groups_for(pilot)
    raw = {i: s for i, (s, _) in origins.items()}
    del origins
    with pq.ParquetFile(db) as f:
        count, extra = roster(f, raw, ref)
        need(
            len(raw) == state["training_groups"]
            and count == state["training_source_shards"]
        )
        need(len(extra) == state["additional_groups"] and raw.keys().isdisjoint(extra))
        verified = {}
        for name, roster_map in (("verified_baseline", raw), ("additional", extra)):
            actual = {
                d: Counter(groups=0, rows=0, eligible_lengths=0, units=0)
                for d in state[name]
            }
            for i, src in sorted(roster_map.items()):
                r = actual[src.split("_", 1)[0]]
                r["groups"] += 1
                meta = f.metadata.row_group(i)
                expected = meta.column(2).statistics
                need(expected.null_count == 0)
                r["rows"] += meta.num_rows
                if expected.max <= 262145 or expected.min > 1048576:
                    continue
                rows = 0
                for batch in f.iter_batches(
                    row_groups=[i], columns=["length"], use_threads=False
                ):
                    arr = batch.column(0)
                    need(arr.null_count == 0)
                    rows += len(arr)
                    keep = pc.and_(pc.greater(arr, 262145), pc.less_equal(arr, 1048576))
                    chosen = pc.filter(arr, keep)
                    r["eligible_lengths"] += len(chosen)
                    # Start with full credit, subtract unfilled space before the row cap.
                    loss = (
                        pc.sum(
                            pc.max_element_wise(
                                0, pc.subtract(524288, pc.cast(chosen, "int64"))
                            )
                        ).as_py()
                        or 0
                    )
                    r["units"] += len(chosen) * 262143 - loss
                need(rows == meta.num_rows)
            verified[name] = actual
        for d, r in state["verified_baseline"].items():
            a = verified["verified_baseline"][d]
            need(
                a["eligible_lengths"] == r["eligible_records"]
                and a["units"] == r["units"]
            )
        need(verified["additional"] == state["additional"])
    return PIN


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--pilot", required=True, type=Path)
    print(verify(parser.parse_args().pilot))
