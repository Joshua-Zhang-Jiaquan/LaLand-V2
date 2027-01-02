"""Selected original training-parent audit. This module never reads a token file."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from stat import S_ISREG
import json
import re

from continuity import metadata, releases
from paired_tails import GUARD, Pair, Tail, allocate, evidence
from paired_tails import scan, verify
from restart_audit import check, digest, file_hash, read

HERE = Path(__file__).resolve().parent
PINS = {
    "tail_scope/DESIGN.md":"4cc4aac865808907eb8b2bcf0c77deed6f52fb1ac380cb48a71e55bd58bacc63",
    "paired_tails/summary.json":"4816ba02ea47baae1cf962eb8ee382dd7cddcfb937264b26e5bf1f7b69791f5b",
    "paired_tails/__init__.py":"88302fd9360990c9b56b8ded2ab404f5e8cedaec5063738d8c262dd51b0538dc",
    "paired_tails/scan.py":"32f9903f2b8200d284161a34de18af5a8fff4f906a813c208dcaa907af8593e2",
    "paired_tails/verify.py":"ab3fd2496633fce3bb059d2303568bc9246ee9d29cdef6f93bef72553dcf573a",
}
TARGETS = 256


def valid(h):
    return type(h) is str and bool(re.fullmatch("[0-9a-f]{64}", h))


def fixed():
    for name, pin in PINS.items():
        check(file_hash(HERE.parent/name) == pin, "changed protocol inputs")
    return read(HERE.parent/"paired_tails/summary.json")


def geometry(parent, pair):
    check(type(parent) is Tail and type(pair) is Pair and parent in (pair.first, pair.second),
          "unknown parent")
    start = parent.length-pair.length
    split = start+pair.exchanged
    target = split+GUARD
    end = target+TARGETS
    check(0 < parent.take <= start < split < target < end <= parent.length
          and pair.exchanged % 4096 == 0 and target-split+1 > 262144
          and end-start < 524288, "ineligible suffix or distance")
    return start, split, target, end


def schedule(pilot):
    plan = fixed()
    ref = scan.inputs()
    tails = scan.join(pilot, ref)
    hosts, native = scan.slots(pilot, tails, ref)
    old = evidence(list(tails.values()), hosts, native, ref["quotas"])
    second = verify.recompute(tails.values(), hosts, native, ref["quotas"])
    check(digest(plan) == digest(dict(protocol=scan.PINS, coverage="ordinary training metadata",
                                      **old)) and digest(old) == digest(second),
          "metadata plans disagree")
    pairs = tuple(allocate(tails.values(), hosts))
    check(Counter(p.first.domain for p in pairs) == {"math":19,"zh":1} and
          len({t.identity for p in pairs for t in (p.first,p.second)}) == 40,
          "changed assigned inventory")
    return pairs


@dataclass(frozen=True)
class Entry:
    parent: Tail
    path: Path
    content: str
    prefix: str
    release: str
    member: str
    row: int
    offset: int

    def bind(self):
        t = self.parent
        check(all(map(valid, (self.content, self.prefix, self.release, self.member)))
              and all(type(k) is int and k >= 0 for k in (self.row,self.offset))
              and int(self.content[:8],16)%1000 >= 15, "parent metadata")
        return [t.identity,t.source,t.length,t.take,str(self.path),self.content,self.prefix,
                self.release,self.member,self.row,self.offset]


def dimensions(path):
    check(type(path.name) is str and path.is_absolute() and path.name == "tokens.u32"
          and path.resolve(strict=True) == path, "redirected unit")
    status = path.lstat()
    check(S_ISREG(status.st_mode) and status.st_size > 0 and status.st_size%4 == 0,
          "invalid physical file")
    return (status.st_dev,status.st_ino),status.st_size//4


def extents(entries):
    physical = {}
    for e in entries:
        ident,size = dimensions(e.path)
        begin = e.parent.offset
        end = begin+e.parent.length
        check(0 <= begin < end <= size, "truncated parent extent")
        prior = physical.setdefault(ident,[])
        check(all(end <= a or b <= begin for a,b in prior), "overlap between selected parents")
        prior.append((begin,end))
    return len(physical)


def members(pilot, selected):
    wanted = {f"{t.group}-{t.offset}":t for t in selected}
    found = {}
    for _,_,folder,info in releases(pilot):
        raw = metadata(folder/"rows.json",20<<20)
        check(sha256(raw).hexdigest() == info["rows"] and info["dev"] is None, "bad rows")
        records = json.loads(raw)
        del raw
        for j,row in enumerate(records):
            start = 0
            for m in row["members"]:
                key = m["doc"]
                if key in wanted:
                    t = wanted[key]
                    check(key not in found and row["task"] == "plain" and row["domain"] == t.domain
                          and t.take == m["take"] and t.source == m["source"]
                          and start+t.take <= info["width"] and m == row["members"][-1],
                          "unexpected training member")
                    found[key] = dict(content=m["hash"],prefix=m["prefix"],release=info["rows"],
                                      member=row["hash"],row=j,offset=start)
                if row["task"] == "plain":
                    start += m["take"]
        del records
    check(set(found) == set(wanted) and
          all(len({r[k] for r in found.values()}) == len(wanted) for k in ("content","prefix")),
          "missing or repeated parents")
    return {wanted[k]:v for k,v in found.items()}


def locate(pilot, pairs):
    import numpy as np
    import parent_lengths as source
    import pyarrow.parquet as pq
    raw = pilot.parent/"hl-pilot-fe920d6/raw"
    meta = read(raw/"provenance.json",source.PROVENANCE)
    avoid = set(meta["excluded_paths"]) | {r[3] for r in meta["ranges"]}
    index = Path(meta["stage"])
    check(index.is_absolute() and source.key(index) == source.INDEX == meta["index_digest"],
          "unrecognized index")
    selected = tuple(t for p in pairs for t in (p.first,p.second))
    found = members(pilot,selected)
    entries = []
    with pq.ParquetFile(index) as db:
        for t in selected:
            group = db.metadata.row_group(t.group)
            source.validate_source(group,t.source)
            path = Path(group.column(0).statistics.min)/"tokens.u32"
            check(str(path) not in avoid, "excluded source file")
            coords = db.read_row_group(t.group, columns=["offset","length"], use_threads=False)
            offsets,lengths = [c.to_numpy() for c in coords.columns]
            check(len(offsets) == len(lengths) == group.num_rows and
                  len(idx := np.flatnonzero(offsets == t.offset)) == 1
                  and int(lengths[idx.item()]) == t.length, "ambiguous or changed source")
            entries.append(Entry(t,path,**found[t]))
    check(tuple(e.parent for e in entries) == selected, "selection changed")
    return tuple(entries)


def audit(pilot):
    check(pilot.resolve(strict=True) == pilot and pilot.is_dir(), "canonical training root required")
    pairs = schedule(pilot)
    entries = locate(pilot,pairs)
    units = extents(entries)
    bounds = [geometry(t,p) for p in pairs for t in (p.first,p.second)]
    record = dict(version=1,plan=PINS["tail_scope/DESIGN.md"],schedule=fixed()["schedule_sha256"],
                  code=file_hash(HERE/"__init__.py"),inputs=digest(PINS),
                  members=digest([e.bind() for e in entries]),pairs=len(pairs),
                  domains={"math":19,"zh":1},sources=len(entries),physical_units=units,
                  min_context=min(c-a for a,b,c,d in bounds),max_context=max(c-a for a,b,c,d in bounds),
                  distance=min(c-b+1 for a,b,c,d in bounds),targets=sum(d-c for a,b,c,d in bounds),
                  training=False,token_files_read=0,model_calls=0)
    return record,pairs,entries
