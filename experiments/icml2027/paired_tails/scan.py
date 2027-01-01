"""Derive a schedule commitment and aggregate counts without opening tokens."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json

from . import BATCH, BURN, DOMAINS, FIRST, LAST, WIDTH, Host, Tail, evidence, need

HERE = Path(__file__).resolve().parent
PINS = {
    "paired_tails/DESIGN.md": "0842a69894d5e6adaa3bbde3782a68f2a8da275e7dd65a4bd84bae56521d56d1",
    "history_ceiling/summary.json": "bfb6c7a4a5b06858847cb9949887e0fc374202c9c11edfc38e9ce4e7ff6d1e43",
    "parent_lengths/__init__.py": "f267864ca1b257bf2dafc52cd0c49795b572c053b40624714b50af063da5802f",
    "continuity/__init__.py": "722726b260f7983bed014d62dc899d9b6fa7fd3fea4d5fe9f12172ec6eb2ddaf",
    "training/config.py": "f2df0fb9edaa3f0567fc65c67e12faa1fc4e44973db8e5ec902774eb31249b03",
}


def inputs():
    for name, pin in PINS.items():
        path = HERE.parent / name
        need(not path.is_symlink() and sha256(path.read_bytes()).hexdigest() == pin)
    return json.loads((HERE.parent / "history_ceiling/summary.json").read_bytes())


def join(pilot, ref):
    import parent_lengths as m
    import numpy as np
    import pyarrow.parquet as pq

    manifest = pilot.parent / "hl-pilot-fe920d6/raw/provenance.json"
    need(m.key(manifest) == m.PROVENANCE == ref["inputs"]["provenance"])
    need(
        m.key(m.HERE.parents[1] / "hl-block200/build.py")
        == m.BUILDER
        == ref["inputs"]["builder"]
    )
    meta = json.loads(manifest.read_bytes())
    index = Path(meta["stage"])
    need(
        index.is_absolute()
        and m.key(index) == m.INDEX == meta["index_digest"] == ref["inputs"]["index"]
    )
    groups, counts = m.groups_for(pilot)
    need(len(groups) == ref["groups"] == 540 and counts[WIDTH] == 1536)
    tails = {}
    n = 0
    with pq.ParquetFile(index) as db:
        need(db.schema.names == ["unit_dir", "offset", "length", "n_target", "source"])
        for i, (source, packed) in sorted(groups.items()):
            need(0 <= i < db.num_row_groups)
            m.validate_source(db.metadata.row_group(i), source)
            data = db.read_row_group(i, columns=["offset", "length"], use_threads=False)
            need(
                data.num_rows == db.metadata.row_group(i).num_rows
                and not any(col.null_count for col in data.columns)
            )
            labels, take, full, last = m.lookup(
                packed, *[col.to_numpy() for col in data.columns]
            )
            n += len(take)
            offsets = np.frombuffer(packed, dtype=np.uint64).reshape(-1, 3)[:, 0]
            for j in np.flatnonzero(full - take > BURN):
                r = Tail(source, i, int(offsets[j]), int(take[j]), int(full[j]))
                doc = f"{r.group}-{r.offset}"
                need(
                    doc not in tails
                    and last[j]
                    and m.DOMAINS[labels[j] % 4] == r.domain
                )
                tails[doc] = r
    need(n == 2841179)
    previous = ref["thresholds"][str(BURN)]["maxima"]["unused_suffix"]["once"]["1"][
        "by_domain"
    ]
    for d in DOMAINS:
        v = [
            min(WIDTH, r.length - r.take) - BURN
            for r in tails.values()
            if r.domain == d
        ]
        need(
            len(v) == previous[d]["eligible_records"] and sum(v) == previous[d]["units"]
        )
    return tails


def slots(pilot, tails, ref):
    from continuity import releases, metadata, spans

    hosts = []
    seen = set()
    hashes = set()
    prefixes = set()
    quotas = Counter()
    native = Counter(dict.fromkeys(DOMAINS, 0))
    plain = Counter()
    for start, num, folder, meta in releases(pilot):
        buf = metadata(folder / "rows.json", 20 << 20)
        need(sha256(buf).hexdigest() == meta["rows"])
        records = json.loads(buf)
        del buf
        need(len(records) == meta["count"])
        w = meta["width"]
        if w == WIDTH:
            need(len(records) == num * BATCH)
        for j, row in enumerate(records):
            protected = False
            for member in row["members"]:
                doc = member["doc"]
                if doc in tails:
                    r = tails[doc]
                    need(
                        doc not in seen
                        and row["task"] == "plain"
                        and row["domain"] == r.domain
                    )
                    need(member["take"] == r.take and member["source"] == r.source)
                    seen.add(doc)
                    hashes.add(member["hash"])
                    prefixes.add(member["prefix"])
                    protected = True
            if w != WIDTH or row["task"] != "plain":
                continue
            d = row["domain"]
            whole = spans(row, w)
            step = start + j // BATCH
            plain[step] += 1
            quotas[d] += 1
            native[d] += sum(max(0, n - BURN) for n in whole)
            if not protected and max(whole) <= BURN:
                hosts.append(Host(step, j % BATCH, d))
        del records
    need(seen == set(tails) and len(seen) == len(hashes) == len(prefixes))
    need(set(plain) == set(range(FIRST, LAST + 1)) and set(plain.values()) == {12})
    need(quotas == Counter(ref["quotas"]))
    prior = ref["thresholds"][str(BURN)]["maxima"]["assigned"]["once"]["1"]["by_domain"]
    need(dict(native) == {d: x["units"] for d, x in prior.items()})
    return hosts, dict(native)


def run(pilot):
    ref = inputs()
    tails = join(pilot, ref)
    hosts, baseline = slots(pilot, tails, ref)
    result = evidence(list(tails.values()), hosts, baseline, ref["quotas"])
    return dict(protocol=PINS, coverage="ordinary training metadata", **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--pilot", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.pilot), sort_keys=True, indent=2))
