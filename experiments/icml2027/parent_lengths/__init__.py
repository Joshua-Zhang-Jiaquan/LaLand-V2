"""Count only contiguous length opportunities among registered ordinary training records."""

from array import array
from collections import Counter
from hashlib import sha256
import hashlib
import json
from pathlib import Path
import numpy as np
from continuity import metadata, releases, require, spans

HERE = Path(__file__).resolve().parent
WIDTHS = (16384, 15936, 65536, 131072, 262144, 524288)
DOMAINS = ("en", "zh", "math", "qa")
TARGETS = WIDTHS[2:]
PROVENANCE = "5ccabaa6f8efa3f216b2c78db66f5e633677cebe13985f61ea915529aca96fc4"
INDEX = "427bbdfdbc436f158eabdcffd3b57c464ed445067187e55d5919326d818aac30"
BUILDER = "5c6e92f653f066e171d82a064f849928e2235f541d3763cf54d50a2ad036e3d3"
COMPARISON = "d46d3f2c6c3ad75951a41ec10cef2678f91aafd468f7980e505bf4479e936f59"


def key(path):
    require(path.is_file() and not path.is_symlink(), "missing or redirected metadata")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def collect(groups, rows, info):
    size = info["width"]
    require(size in WIDTHS and info["dev"] is None, "unregistered packet")
    seen = Counter()
    for row in rows:
        task = row["task"]
        seen[task] += 1
        if task != "plain":
            continue
        lengths = spans(row, size)
        require(
            not row["answers"] and not row["annotations"] and sum(lengths) == size,
            "linked or incomplete row",
        )
        label = WIDTHS.index(size) * 4 + DOMAINS.index(row["domain"])
        for j, member in enumerate(row["members"]):
            group, offset = map(int, member["doc"].split("-"))
            require(
                group >= 0
                and 0 <= offset < 2**63
                and member["doc"] == f"{group}-{offset}",
                "record ID",
            )
            source = member["source"]
            if group not in groups:
                groups[group] = (source, array("Q"))
            registered, store = groups[group]
            require(registered == source, "mixed source group")
            store.extend(
                (offset, member["take"], 2 * label + int(j == len(lengths) - 1))
            )
    require(
        dict(seen) == info["tasks"] and sum(seen.values()) == info["count"],
        "task mismatch",
    )
    return seen["plain"]


def groups_for(root):
    result = {}
    counts = Counter()
    for _, _, folder, meta in releases(root):
        buf = metadata(folder / "rows.json", 20 << 20)
        require(sha256(buf).hexdigest() == meta["rows"], "wrong training metadata")
        counts[meta["width"]] += collect(result, json.loads(buf), meta)
        del buf
    return result, counts


def lookup(group, offsets, lengths):
    table = np.frombuffer(group, dtype=np.uint64).reshape(-1, 3).astype(np.int64)
    query, take, detail = table.T
    require(
        len(query) > 0 and len(np.unique(query)) == len(query),
        "duplicate training record",
    )
    require(
        offsets.shape == lengths.shape
        and offsets.ndim == 1
        and len(offsets) > 0
        and offsets.dtype.kind in "ui"
        and lengths.dtype.kind in "ui",
        "metadata geometry",
    )
    if not np.all(offsets[1:] > offsets[:-1]):
        order = np.argsort(offsets)
        offsets, lengths = offsets[order], lengths[order]
        require(np.all(offsets[1:] > offsets[:-1]), "ambiguous index")
    pos = np.searchsorted(offsets, query)
    require(
        np.all(pos < len(offsets)) and np.array_equal(offsets[pos], query),
        "missing offset",
    )
    full = lengths[pos].astype(np.int64)
    end = detail % 2
    require(
        np.all((full >= 1024) & (full <= 1048576) & (take > 0) & (take <= full))
        and np.all((end == 1) | (full == take)),
        "unexpected truncation",
    )
    return (detail // 2, take, full, end)


def validate_source(metadata, source):
    # Verify the original admission filters before reading even the two projected columns.
    f, _, n, t, s = [metadata.column(j).statistics for j in range(5)]
    require(
        all(a is not None and a.has_min_max for a in (f, n, t, s))
        and f.min == f.max
        and t.min == t.max == 0
        and s.min == s.max == source
        and n.max >= 1024,
        "source not homogeneous or outside original admission rules",
    )


def scan(db, groups):
    require(
        db.schema.names == ["unit_dir", "offset", "length", "n_target", "source"],
        "source schema",
    )
    pieces = []
    for i in sorted(groups):
        require(0 <= i < db.num_row_groups, "unknown row group")
        src, group = groups[i]
        validate_source(db.metadata.row_group(i), src)
        values = db.read_row_group(i, columns=["offset", "length"], use_threads=False)
        pieces.append(lookup(group, *[c.to_numpy() for c in values.columns]))
    require(len(pieces) > 0, "empty scan")
    return tuple(np.concatenate(v) for v in zip(*pieces, strict=True))


def describe(x):
    positive = np.maximum(0, x - 262145)
    return dict(
        positions=int(x.sum()),
        members=int((x > 0).sum()),
        targets_past_262144=int(positive.sum()),
        sources_with_256_after_262144=int((positive >= 256).sum()),
        disjoint_256_after_262144=int((positive // 256).sum()),
        windows={
            str(k): dict(
                members=int((x >= k).sum()),
                complete=int((x // k).sum()),
                capacity=int((x // k).sum()) * k,
            )
            for k in TARGETS
        },
    )


def summarize(labels, taken, parent, end, counts, prior):
    require(
        labels.shape == taken.shape == parent.shape == end.shape
        and labels.ndim == 1
        and np.all((labels >= 0) & (labels < len(WIDTHS) * len(DOMAINS)))
        and np.all((taken <= parent) & (taken > 0)),
        "bad population",
    )

    def detail(mask):
        x = taken[mask]
        y = parent[mask]
        tail = y - x
        return dict(
            plain_rows=int(end[mask].sum()),
            taken=describe(x),
            parent=describe(y),
            tail=describe(tail),
        )

    by_width = {}
    for i, w in enumerate(WIDTHS):
        keep = labels // 4 == i
        q = detail(keep)
        require(
            counts[w] == q["plain_rows"] and q["taken"]["positions"] == counts[w] * w,
            "plain denominator mismatch",
        )
        if w >= 65536:
            earlier = prior[str(w)]
            require(
                earlier["plain_rows"] == counts[w]
                and earlier["plain_ce_tokens"] == q["taken"]["positions"],
                "original continuity disagrees",
            )
            x = taken[keep]
            for threshold, row in earlier["by_minimum_prior_tokens"].items():
                available = np.maximum(0, x - int(threshold))
                require(
                    int(available.sum()) == row["plain_ce_tokens"]
                    and int((available // 256).sum()) == row["disjoint_continuations"]
                    and int((available >= 256).sum())
                    == row["members_with_continuation"],
                    "wrong prior exposure",
                )
        by_width[str(w)] = q
    by_domain = {d: detail(labels % 4 == k) for k, d in enumerate(DOMAINS)}
    total = detail(np.ones(labels.shape, dtype=bool))
    for partition in (by_width, by_domain):
        for kind in ("taken", "parent", "tail"):
            require(
                sum(v[kind]["positions"] for v in partition.values())
                == total[kind]["positions"],
                "bad partition",
            )
    return dict(total=total, by_width=by_width, by_domain=by_domain)


def run(pilot):
    import pyarrow.parquet as pq

    manifest = pilot.parent / "hl-pilot-fe920d6/raw/provenance.json"
    comparison = HERE.parent / "continuity/exposure.json"
    require(
        key(manifest) == PROVENANCE
        and key(comparison) == COMPARISON
        and key(HERE.parents[1] / "hl-block200/build.py") == BUILDER,
        "wrong corpus or packer",
    )
    ref = json.loads(manifest.read_bytes())
    index = Path(ref["stage"])
    require(
        index.is_absolute() and key(index) == ref["index_digest"] == INDEX,
        "incorrect training index",
    )
    groups, counts = groups_for(pilot)
    with pq.ParquetFile(index) as db:
        fields = scan(db, groups)
    prior = json.loads(comparison.read_bytes())["scheduled_including_prefix"]
    return dict(
        split="ordinary training",
        training_packets=110,
        admitted_groups=len(groups),
        inputs=dict(
            index=INDEX, provenance=PROVENANCE, builder=BUILDER, prior=COMPARISON
        ),
        implementation=key(Path(__file__)),
        **summarize(*fields, counts, prior),
    )
