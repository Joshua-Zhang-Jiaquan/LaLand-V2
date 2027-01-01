"""Strict membership in training shard pairs. Do not project unregistered rows."""

from collections import Counter
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DESIGN = "5a2e80f333e88890bde0968a63bc3108790bf1872c0ab60e5763aa6faf794311"
PUBLISHED = "5ea93d0bb9ac793d5675b41da049dda511cad520d3c97274b08376bb5b9880fa"
SAMPLER = "d5e22216519a54b1e6d98ac35f6da7570b7656f6476bd6cb17f9ddd976613294"
CEILING = "bfb6c7a4a5b06858847cb9949887e0fc374202c9c11edfc38e9ce4e7ff6d1e43"


def need(x):
    if not x:
        raise ValueError("invalid training metadata")


def mix(ref):
    counts = Counter()
    for _, source, _, _, _, n in ref["ranges"]:
        counts[source] += n
    total = sum(counts.values())
    want = {s: 4096 * v / total for s, v in counts.items()}
    weights = {s: int(x) for s, x in want.items()}
    for s in sorted(weights, key=lambda s: weights[s] - want[s])[
        : 4096 - sum(weights.values())
    ]:
        weights[s] += 1
    need(sum(weights.values()) == 4096)
    return {k for k, n in weights.items() if n > 0}


def singleton(group, index):
    stats = group.column(index).statistics
    if (
        stats is not None
        and stats.has_min_max
        and stats.min == stats.max
        and stats.null_count == 0
    ):
        return stats.min
    return None


def roster(db, native, ref):
    need(db.schema.names == ["unit_dir", "offset", "length", "n_target", "source"])
    positive = mix(ref)
    disallowed = set(ref["excluded_paths"]) | {item[3] for item in ref["ranges"]}
    members = set()
    for k, s in native.items():
        need(type(k) is int and 0 <= k < db.num_row_groups and s in positive)
        unit = singleton(db.metadata.row_group(k), 0)
        need(
            type(unit) is str
            and Path(unit).is_absolute()
            and unit + "/tokens.u32" not in disallowed
        )
        members.add((s, unit))
    matched = {}
    for i in range(db.num_row_groups):
        row = db.metadata.row_group(i)
        s = singleton(row, 4)
        if (s, singleton(row, 0)) not in members:
            continue
        if singleton(row, 3) != 0:
            continue
        stat = row.column(2).statistics
        need(stat is not None and stat.has_min_max and stat.null_count == 0)
        if stat.max >= 1024:
            matched[i] = s
    need(native.items() <= matched.items())
    return len(members), {i: s for i, s in matched.items() if i not in native}


def run(pilot):
    from parent_lengths import groups_for, DOMAINS, INDEX, BUILDER, PROVENANCE, key
    from parent_lengths.supply import scan
    import pyarrow.parquet as pq

    ctl = HERE.parent
    provenance = pilot.parent / "hl-pilot-fe920d6/raw/provenance.json"
    source = ctl / "parent_lengths/supply.json"
    history = ctl / "history_ceiling/summary.json"
    for path, digest in (
        (HERE / "DESIGN.md", DESIGN),
        (source, PUBLISHED),
        (history, CEILING),
        (provenance, PROVENANCE),
        (ctl.parent / "hl-block200/build.py", BUILDER),
        (ctl.parent / "hl-nex-pilot/long_context/src/sample.py", SAMPLER),
    ):
        need(key(path) == digest)
    known = json.loads(source.read_bytes())
    ref = json.loads(provenance.read_bytes())
    index = Path(ref["stage"])
    need(index.is_absolute() and key(index) == INDEX == ref["index_digest"])
    expected = json.loads(history.read_bytes())["thresholds"]["262145"]["maxima"][
        "all_groups"
    ]["once"]["1"]["by_domain"]
    groups, _ = groups_for(pilot)
    native = {i: s for i, (s, _) in groups.items()}
    del groups
    need(len(native) == 540)
    with pq.ParquetFile(index) as db:
        count, extra = roster(db, native, ref)
        check = scan(db, native)
        for d, sizes in known["by_domain"].items():
            need(all(check[d][k] == v for k, v in sizes["sizes"].items()))
            need(all(check[d][k] == v["raw"] for k, v in sizes["windows"].items()))
        stats = {
            d: dict(groups=0, rows=0, eligible_lengths=0, units=0) for d in DOMAINS
        }
        for i, s in sorted(extra.items()):
            domain = s.partition("_")[0]
            lengths = db.read_row_group(
                i, columns=["length"], use_threads=False
            ).column(0)
            need(
                lengths.null_count == 0
                and len(lengths) == db.metadata.row_group(i).num_rows
            )
            x = lengths.to_numpy()
            need(x.dtype.kind in "iu" and x.ndim == 1 and x.size and x.min() >= 0)
            detail = stats[domain]
            detail["groups"] += 1
            detail["rows"] += len(x)
            y = x[(x >= 262146) & (x <= 1048576)]
            detail["eligible_lengths"] += len(y)
            detail["units"] += sum(min(int(n), 524288) - 262145 for n in y)
    return dict(
        protocol=DESIGN,
        inventory=PUBLISHED,
        history=CEILING,
        training_groups=len(native),
        training_source_shards=count,
        additional_groups=len(extra),
        verified_baseline=expected,
        additional=stats,
    )


if __name__ == "__main__":
    import argparse

    opts = argparse.ArgumentParser(allow_abbrev=False)
    opts.add_argument("--pilot", type=Path, required=True)
    print(json.dumps(run(opts.parse_args().pilot), sort_keys=True, indent=2))
