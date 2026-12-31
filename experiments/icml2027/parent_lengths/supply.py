"""Unfiltered length ceilings in the registered ordinary training groups."""

from collections import Counter
import json
from pathlib import Path
import numpy as np
from . import (
    BUILDER,
    DOMAINS,
    HERE,
    INDEX,
    PROVENANCE,
    TARGETS,
    groups_for,
    key,
    require,
    validate_source,
)

PINS = {
    "opportunities.json": "aafa27aadbe5ae9ed1736f363f6042d73a0081fa5d9067200c3559d71ba04ae2",
    "placement.json": "528a5ef2eb8bfa60778a6abb96d7a5c8529789874aa672a2a9ddc89595623dc2",
    "SOURCE_BOUND.md": "348d819c54d0e697a3b11dc19976df232d086e96e4a9153db1c2efce15a484f8",
    "__init__.py": "f267864ca1b257bf2dafc52cd0c49795b572c053b40624714b50af063da5802f",
}
LIMIT = 1_048_576


def histogram(x):
    require(
        x.ndim == 1 and x.size and x.dtype.kind in "ui" and x.min() >= 0,
        "invalid lengths",
    )
    y = x[(x >= 1024) & (x <= LIMIT)]
    result = Counter(
        rows=int(x.size),
        too_short=int((x < 1024).sum()),
        over_limit=int((x > LIMIT).sum()),
        within_limits=int(y.size),
    )
    result.update({str(k): int((y >= k).sum()) for k in TARGETS})
    return result


def scan(db, sources):
    require(
        db.schema.names == ["unit_dir", "offset", "length", "n_target", "source"],
        "source schema",
    )
    counts = {domain: Counter() for domain in DOMAINS}
    for i, src in sorted(sources.items()):
        require(0 <= i < db.num_row_groups, "unknown group")
        domain, tag, name = src.partition("_")
        require(domain in counts and tag and name, "domain mismatch")
        meta = db.metadata.row_group(i)
        validate_source(meta, src)
        lengths = db.read_row_group(i, columns=["length"], use_threads=False)
        require(
            lengths.num_rows == meta.num_rows and lengths.column(0).null_count == 0,
            "missing length",
        )
        counts[domain].update(histogram(lengths.column(0).to_numpy()))
    return counts


def bound(counts, previous, slots):
    result = {}
    total = {str(k): Counter() for k in TARGETS}
    for domain in DOMAINS:
        x = counts[domain]
        require(
            x["rows"] == x["within_limits"] + x["over_limit"] + x["too_short"]
            and x["within_limits"] >= previous[domain]["parent"]["members"],
            "missing records",
        )
        windows = {}
        used = 0
        prev_raw = prev_other = 0
        for w in reversed(TARGETS):
            k = str(w)
            raw = x[k]
            pid = previous[domain]["parent"]["windows"][k]["members"]
            other = raw - pid
            s = slots[domain][k]
            require(
                prev_raw <= raw <= x["within_limits"]
                and other >= prev_other
                and pid == s["eligible"]
                and s["plain_slots"] >= 0,
                "inconsistent record counts",
            )
            prev_raw, prev_other = raw, other
            possible = min(other - used, s["plain_slots"])
            windows[k] = dict(
                raw=raw,
                ordinary=pid,
                other_ceiling=other,
                slots=s["plain_slots"],
                widest_first_ceiling=possible,
                minimum_shortfall=s["plain_slots"] - possible,
            )
            total[k].update(windows[k])
            used += possible
        result[domain] = dict(
            sizes={k: v for k, v in x.items() if not k.isdecimal()}, windows=windows
        )
    return dict(
        by_domain=result,
        windows=total,
        sizes=sum((Counter(d["sizes"]) for d in result.values()), Counter()),
    )


def run(pilot):
    import pyarrow.parquet as pq

    for f, h in PINS.items():
        require(key(HERE / f) == h, "changed protocol or previous inventory")
    manifest = pilot.parent / "hl-pilot-fe920d6/raw/provenance.json"
    require(
        key(manifest) == PROVENANCE
        and key(HERE.parents[1] / "hl-block200/build.py") == BUILDER,
        "wrong training inputs",
    )
    ref = json.loads(manifest.read_bytes())
    index = Path(ref["stage"])
    require(
        index.is_absolute() and key(index) == ref["index_digest"] == INDEX,
        "wrong index",
    )
    previous = json.loads((HERE / "opportunities.json").read_bytes())
    slots = json.loads((HERE / "placement.json").read_bytes())["placement"]["parent"][
        "domains"
    ]
    groups, _ = groups_for(pilot)
    sources = {i: src for i, (src, _) in groups.items()}
    del groups
    require(
        len(sources) == previous["admitted_groups"] == 540, "different group population"
    )
    with pq.ParquetFile(index) as db:
        counts = scan(db, sources)
    return dict(
        scope="Size-only ceiling in training groups. Other rows may be excluded, duplicated or already assigned.",
        projected_columns=["length"],
        groups=len(sources),
        inputs=dict(index=INDEX, provenance=PROVENANCE, builder=BUILDER, prior=PINS),
        code=key(Path(__file__)),
        **bound(counts, previous["by_domain"], slots),
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--pilot", type=Path, required=True)
    print(
        json.dumps(run(p.parse_args().pilot), indent=2, sort_keys=True, allow_nan=False)
    )
