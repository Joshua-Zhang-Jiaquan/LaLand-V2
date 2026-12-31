"""Independent histogram check and an aggregate counterfactual for future training data."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from continuity import releases, require
from . import HERE, WIDTHS, DOMAINS, TARGETS, PROVENANCE, INDEX, key

BOUND = "aafa27aadbe5ae9ed1736f363f6042d73a0081fa5d9067200c3559d71ba04ae2"


def maximum(slots, eligible):
    """Widest stage first. Each eligible threshold set is contained in the next."""
    require(set(slots) == set(eligible) == set(TARGETS), "wrong widths")
    used = 0
    previous = 0
    totals = {}
    for width in reversed(TARGETS):
        count = eligible[width]
        require(
            type(count) is int
            and type(slots[width]) is int
            and slots[width] >= 0
            and count >= previous,
            "non-nested capacity",
        )
        filled = min(slots[width], count - used)
        totals[str(width)] = dict(
            eligible=count,
            already_reserved=used,
            plain_slots=slots[width],
            distinct_rows=filled,
            positions=filled * width,
        )
        used += filled
        previous = count
    return totals


def coverage(report, slots):
    out = {}
    for view in ("parent", "tail"):
        tables = {
            d: maximum(
                slots[d],
                {
                    k: report["by_domain"][d][view]["windows"][str(k)]["members"]
                    for k in TARGETS
                },
            )
            for d in DOMAINS
        }
        total = {}
        for w in TARGETS:
            n = str(w)
            groups = [t[n] for t in tables.values()]
            count = sum(t["distinct_rows"] for t in groups)
            size = sum(t["plain_slots"] for t in groups)
            require(
                size == report["by_width"][n]["plain_rows"] and size > 0,
                "changed number of slots",
            )
            total[n] = dict(
                plain_slots=size,
                distinct_rows=count,
                positions=count * w,
                fraction=count / size,
                by_domain={k: v[n]["distinct_rows"] for k, v in tables.items()},
            )
        out[view] = dict(totals=total, domains=tables)
    return out


def verify(pilot):
    """Second join. Only row-final members can have a discarded suffix."""
    import pyarrow.parquet as pq
    import pyarrow.compute as pc
    import pyarrow as pa

    source = HERE / "opportunities.json"
    manifest = pilot.parent / "hl-pilot-fe920d6/raw/provenance.json"
    require(key(source) == BOUND and key(manifest) == PROVENANCE, "untrusted parent")
    index = Path(json.loads(manifest.read_bytes())["stage"])
    require(index.is_absolute() and key(index) == INDEX, "untrusted metadata index")
    report = json.loads(source.read_bytes())
    slots = {d: dict.fromkeys(TARGETS, 0) for d in DOMAINS}
    ends = defaultdict(dict)
    source_names = {}
    taken = 0
    total = 0
    for _, _, folder, meta in releases(pilot):
        text = folder / "rows.json"
        require(key(text) == meta["rows"], "packet metadata")
        plain = 0
        for row in json.loads(text.read_bytes()):
            if row["task"] != "plain":
                continue
            plain += 1
            domain = row["domain"]
            if meta["width"] in TARGETS:
                slots[domain][meta["width"]] += 1
            member = row["members"][-1]
            g, start = map(int, member["doc"].split("-"))
            require(
                start not in ends[g]
                and source_names.setdefault(g, member["source"]) == member["source"],
                "missing unique endpoint",
            )
            ends[g][start] = (domain, member["take"])
            taken += sum(m["take"] for m in row["members"])
            total += len(row["members"])
        require(plain == meta["tasks"]["plain"], "task count")
    suffix = {d: Counter() for d in DOMAINS}
    with pq.ParquetFile(index) as db:
        require(
            db.schema.names == ["unit_dir", "offset", "length", "n_target", "source"],
            "schema",
        )
        for i, lookup in sorted(ends.items()):
            require(0 <= i < db.num_row_groups, "invalid row group")
            stats = [
                db.metadata.row_group(i).column(j).statistics for j in (0, 2, 3, 4)
            ]
            f, n, t, s = stats
            require(
                f.min == f.max
                and n.max >= 1024
                and t.min == t.max == 0
                and s.min == s.max == source_names[i],
                "unapproved metadata group",
            )
            tab = db.read_row_group(i, columns=["offset", "length"], use_threads=False)
            select = pc.is_in(
                tab["offset"], value_set=pa.array(list(lookup), type=tab["offset"].type)
            )
            rows = tab.filter(select)
            require(rows.num_rows == len(lookup), "wrong endpoint count")
            for ix, length in zip(
                rows["offset"].to_pylist(), rows["length"].to_pylist(), strict=True
            ):
                domain, prefix = lookup.pop(ix)
                require(
                    0 < prefix <= length <= 1048576 and length >= 1024, "bad prefix"
                )
                suffix[domain][length - prefix] += 1
            require(not lookup, "unmatched endpoints")
    require(
        taken == report["total"]["taken"]["positions"]
        and total == report["total"]["taken"]["members"],
        "wrong selected corpus",
    )
    for domain, hist in suffix.items():
        data = report["by_domain"][domain]["tail"]
        require(
            sum(hist.values()) == report["by_domain"][domain]["plain_rows"]
            and sum(n * f for n, f in hist.items()) == data["positions"]
            and sum(f for n, f in hist.items() if n > 0) == data["members"],
            "unmatched tail totals",
        )
        for w in TARGETS:
            detail = data["windows"][str(w)]
            require(
                sum(f for n, f in hist.items() if n >= w) == detail["members"]
                and sum((n // w) * f for n, f in hist.items()) == detail["complete"],
                "window capacity",
            )
        require(
            sum(max(0, n - 262145) * f for n, f in hist.items())
            == data["targets_past_262144"]
            and sum(f for n, f in hist.items() if n >= 262401)
            == data["sources_with_256_after_262144"]
            and sum((max(0, n - 262145) // 256) * f for n, f in hist.items())
            == data["disjoint_256_after_262144"],
            "wrong strict-distance counts",
        )
    return dict(
        version=1,
        calculation="widest first within each domain and at most one window per record",
        source=BOUND,
        code=key(Path(__file__)),
        metadata_only=True,
        groups=len(ends),
        matched_endpoints=sum(sum(h.values()) for h in suffix.values()),
        placement=coverage(report, slots),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--pilot", type=Path, required=True)
    print(
        json.dumps(
            verify(p.parse_args().pilot), indent=2, sort_keys=True, allow_nan=False
        )
    )
