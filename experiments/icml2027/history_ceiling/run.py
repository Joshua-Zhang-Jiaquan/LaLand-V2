"""Reproduce bounds from the pinned ordinary metadata. No model or token reads."""

import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np

import parent_lengths as p
from parent_lengths import supply
from . import demand, ceilings, WIDTH, HISTORY, shortages

HERE = Path(__file__).resolve().parent
PINS = {
    "supply.json": "5ea93d0bb9ac793d5675b41da049dda511cad520d3c97274b08376bb5b9880fa",
    "supply.py": "26428b05acc5cafd37c801be310c755ad3cdd0b581e1769f5c9555e051d0f7a1",
    **supply.PINS,
}


def counts_for(array):
    return Counter(map(int, array[(array >= HISTORY) & (array <= supply.LIMIT)]))


def difference(all_lengths, selected):
    demand(all(all_lengths.get(k, 0) >= v > 0 for k, v in selected.items()))
    return all_lengths - selected


def distribution(db, sources, ref):
    demand(db.schema.names == ["unit_dir", "offset", "length", "n_target", "source"])
    counts = {d: Counter() for d in p.DOMAINS}
    audit = {d: Counter() for d in p.DOMAINS}
    for i, (src, _) in sorted(sources.items()):
        domain, sep, suffix = src.partition("_")
        demand(domain in counts and sep and suffix and 0 <= i < db.num_row_groups)
        meta = db.metadata.row_group(i)
        p.validate_source(meta, src)
        col = db.read_row_group(i, columns=["length"], use_threads=False).column(0)
        demand(col.null_count == 0 and len(col) == meta.num_rows)
        a = col.to_numpy()
        audit[domain].update(supply.histogram(a))
        counts[domain].update(counts_for(a))
    for d, r in ref.items():
        demand(all(audit[d][k] == x for k, x in r["sizes"].items()))
        demand(all(audit[d][k] == x["raw"] for k, x in r["windows"].items()))
    return counts


def run(pilot):
    import pyarrow.parquet as pq

    demand(
        p.key(HERE / "DESIGN.md")
        == "2f30d62bfc421a1f58cfa20ab92770096750bf668f476ca916da7a2d81bdc8d3"
    )
    demand(all(p.key(p.HERE / k) == x for k, x in PINS.items()))
    manifest = pilot.parent / "hl-pilot-fe920d6/raw/provenance.json"
    demand(
        p.key(manifest) == p.PROVENANCE
        and p.key(p.HERE.parents[1] / "hl-block200/build.py") == p.BUILDER
    )
    meta = json.loads(manifest.read_bytes())
    index = Path(meta["stage"])
    demand(index.is_absolute() and p.key(index) == meta["index_digest"] == p.INDEX)
    previous = json.loads((p.HERE / "opportunities.json").read_bytes())
    sizes = json.loads((p.HERE / "supply.json").read_bytes())["by_domain"]
    seats = {d: v["windows"][str(WIDTH)]["slots"] for d, v in sizes.items()}
    groups, rows = p.groups_for(pilot)
    demand(len(groups) == 540 and rows[WIDTH] == sum(seats.values()) == 1536)
    with pq.ParquetFile(index) as db:
        raw = distribution(db, groups, sizes)
        labels, take, full, end = p.scan(db, groups)
    del groups
    cases = {k: {} for k in ("assigned", "selected", "unused_suffix", "other")}
    cases["all_groups"] = raw
    for i, d in enumerate(p.DOMAINS):
        idx = labels % len(p.DOMAINS) == i
        wide = idx & (labels // len(p.DOMAINS) == p.WIDTHS.index(WIDTH))
        demand(
            int(end[wide].sum()) == seats[d]
            and int(take[wide].sum()) == seats[d] * WIDTH
        )
        for k, src, values in (
            ("assigned", "taken", take[idx]),
            ("selected", "parent", full[idx]),
            ("unused_suffix", "tail", full[idx] - take[idx]),
        ):
            expected = previous["by_domain"][d][src]
            demand(p.describe(values) == expected)
            cases[k][d] = counts_for(values)
            demand(
                sum(cases[k][d].values())
                == expected["windows"][str(HISTORY)]["members"]
            )
        cases["other"][d] = difference(raw[d], cases["selected"][d])
        demand(
            sum(cases["other"][d].values())
            == sizes[d]["windows"][str(HISTORY)]["other_ceiling"]
        )
    result = {}
    for h in (HISTORY, HISTORY + 1):
        r = {k: ceilings(v, seats, h) for k, v in cases.items()}
        actual = np.maximum(0, take - h)
        demand(int(actual.sum()) == (68058 if h == HISTORY else 68056))
        demand(int(actual.max()) <= WIDTH - h and int((actual // 256).sum()) == 264)
        for u, observed in (
            ("1", int(actual.sum())),
            ("256", int((actual // 256).sum())),
        ):

            def total(k):
                return r[k]["disjoint"][u]["total"]["units"]

            demand(
                observed
                == total("assigned")
                <= total("selected")
                <= total("all_groups")
            )
            demand(
                total("other") <= total("all_groups")
                and total("unused_suffix") <= total("selected")
            )
        result[str(h)] = dict(
            scheduled=dict(
                targets=int(actual.sum()), blocks=int((actual // 256).sum())
            ),
            maxima=r,
            ideal_additions={
                k: shortages(
                    v["disjoint"]["1"]["total"]["units"], sum(seats.values()), h
                )
                for k, v in r.items()
            },
        )
    return dict(
        ordinary_targets=rows[WIDTH] * WIDTH,
        unit_sizes=[1, 256],
        quotas=seats,
        width=WIDTH,
        groups=540,
        inputs=dict(
            inventory=PINS, provenance=p.PROVENANCE, index=p.INDEX, builder=p.BUILDER
        ),
        method={k: p.key(HERE / k) for k in ("__init__.py", "run.py", "DESIGN.md")},
        thresholds=result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--pilot", type=Path, required=True)
    print(
        json.dumps(
            run(parser.parse_args().pilot), sort_keys=True, indent=2, allow_nan=False
        )
    )
