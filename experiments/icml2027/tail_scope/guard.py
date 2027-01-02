"""Private in-memory bounds for the fixed, previously hashed training records."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import os
import stat

from continuity import metadata, releases
from paired_tails import GUARD
from restart_audit import check, digest, file_hash, read
from . import HERE, TARGETS, audit, dimensions, geometry

AUDIT = "ecbaea931365fb58f4c94f8e1be064b041e6e39303048c4c1deacc90b69b8b19"
STATUS = "16b583ed555cddf8bcf45729be4ddca499eaa52cd5ff725a617a9cd184ab8ca4"
STUDY = "e24d768207e8b4e3a4684ba9267d011ee6f686ed8f0ce17c5593d4af619aa313"
PLAN = "153829470057f7e79b3c43a8bc609c1598eef2b1bbc48637888df9da362f669c"


def pin():
    status = read(HERE/"status.json", STATUS)
    check(digest(status) == AUDIT and status["pairs"] == 20 and status["sources"] == 40
          and status["domains"] == {"zh":1,"math":19} and status["distance"] == GUARD+1
          and status["targets"] == 40*TARGETS and status["token_files_read"] == 0
          and file_hash(HERE.parent/"training_shards/study.py") == STUDY
          and file_hash(HERE.parent/"distant_opening/DESIGN.md") == PLAN, "protocol changed")
    return status


def status_key(s):
    check(stat.S_ISREG(s.st_mode) and s.st_size > 0 and s.st_size % 4 == 0, "bad unit")
    return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)


def read_region(path, state, start, count):
    """Use a single named extent. No read-ahead into neighboring records in userspace."""
    check(type(start) is type(count) is int and 0 <= start and 0 < count <= 1048576
          and 4*(start+count) <= state[2] and path == path.resolve(strict=True)
          and path.name == "tokens.u32" and status_key(path.lstat()) == state,
          "outside original extent")
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        check(status_key(os.fstat(fd)) == state, "source replaced")
        data = os.pread(fd,4*count,4*start)
        check(len(data) == 4*count and state == status_key(os.fstat(fd)) == status_key(path.lstat()),
              "short read or changed unit")
    finally:
        os.close(fd)
    return data


def check_inventory(pilot, entries):
    """Recheck every post-screen training membership, without any holdout inputs."""
    from parent_lengths import INDEX, PROVENANCE
    from training_shards.study import mix, singleton
    import pyarrow.parquet as pq

    ref = read(pilot.parent/"hl-pilot-fe920d6/raw/provenance.json", PROVENANCE)
    index = Path(ref["stage"])
    check(file_hash(index) == INDEX == ref["index_digest"],"index changed")
    active = mix(ref)
    disallowed = set(ref["excluded_paths"]) | {r[3] for r in ref["ranges"]}
    contents = {e.content:e for e in entries}
    prefixes = {e.prefix:e for e in entries}
    docs = {f"{e.parent.group}-{e.parent.offset}":e for e in entries}
    by_path = defaultdict(list)
    for e in entries:
        by_path[dimensions(e.path)[0]].append(e)
    check(len(contents)==len(prefixes)==len(docs)==len(entries)==40
          and set(contents).isdisjoint(prefixes), "ambiguous commitments")
    checked = Counter()
    groups = {}
    packets = {}
    with pq.ParquetFile(index) as db:
        def resolve(i):
            if i not in groups:
                check(0 <= i < db.num_row_groups, "invalid training group")
                group = db.metadata.row_group(i)
                src, unit = singleton(group,4), singleton(group,0)
                check(src in active and type(unit) is str and singleton(group,3) == 0 and
                      all(group.column(k).statistics is not None and
                          group.column(k).statistics.null_count == 0 for k in (1,2)),
                      "unusable source group")
                path = Path(unit)/"tokens.u32"
                check(path.is_absolute() and str(path) not in disallowed, "excluded unit")
                uid, size = dimensions(path)
                groups[i] = src, uid, size
            return groups[i]

        for _,_,folder,meta in releases(pilot):
            buf = metadata(folder/"rows.json",20<<20)
            check(sha256(buf).hexdigest() == meta["rows"] and meta["dev"] is None
                  and meta["rows"] not in packets, "unbound metadata")
            records = json.loads(buf)
            del buf
            width = meta["width"]
            check(len(records) == meta["count"], "record count")
            packets[meta["rows"]] = folder,meta
            for j,row in enumerate(records):
                address = 0
                for m in row["members"]:
                    k, offset = map(int,m["doc"].split("-"))
                    size = m["take"]
                    check(m["doc"] == f"{k}-{offset}" and type(size) is int and size > 0,
                          "member geometry")
                    key = docs.get(m["doc"])
                    check(key is contents.get(m["hash"]) is prefixes.get(m["prefix"])
                          and m["hash"] not in prefixes and m["prefix"] not in contents,
                          "collision with another training member")
                    if key is not None:
                        check((key.release,key.row,key.member,key.offset,key.parent.take) ==
                              (meta["rows"],j,row["hash"],address,size)
                              and row["task"] == "plain" and address+size==width,
                              "training coordinates changed")
                        checked[key] += 1
                    src,uid,end = resolve(k)
                    check(m["source"] == src and 0 <= offset < offset+size <= end, "wrong source")
                    for owner in by_path.get(uid,()):
                        t = owner.parent
                        check(owner is key or offset+size <= t.offset or
                              t.offset+t.length <= offset, "assignment intersects a selected parent")
                    address += size
                check(address == width, "incomplete original row")
            del records
    check(checked == Counter(entries) and len(packets) == 110, "incomplete custody")
    return packets


@dataclass(frozen=True)
class Source:
    entry: object
    state: tuple
    row_path: Path
    row_state: tuple
    width: int

    def load(self):
        t = self.entry.parent
        x = read_region(self.entry.path,self.state,t.offset,t.length)
        check(sha256(x).hexdigest() == self.entry.content, "changed full parent")
        row = read_region(self.row_path,self.row_state,self.width*self.entry.row,self.width)
        start = 4*self.entry.offset
        check(sha256(row).hexdigest() == self.entry.member and
              row[start:] == x[:4*t.take], "original training prefix differs")
        return x


def unique(series):
    for values in series.values():
        check(len(values) == len(set(values)) == 40, "non-distinct diagnostic inputs")


class Guard:
    """Prepare all metadata and extents before any record bytes. Never persist token arrays."""
    def __init__(self, pilot):
        expected = pin()
        r,pairs,entries = audit(pilot)
        check(r == expected and digest(r) == AUDIT, "wrong source status")
        current = check_inventory(pilot,entries)
        self.pairs,self.entries = pairs,entries
        self.sources = {}
        for e in entries:
            folder,info = current[e.release]
            rp = folder/"tokens.u32"
            width = info["width"]
            check(rp == rp.resolve(strict=True) and dimensions(rp)[1] == info["positions"]
                  and 0 <= e.row < info["count"] and e.offset+e.parent.take == width,
                  "changed source slot")
            self.sources[e] = Source(e,status_key(e.path.lstat()),rp,status_key(rp.lstat()),width)

    def load(self, e):
        check(e in self.sources, "unregistered source")
        return self.sources[e].load()

    def pairs_in_order(self):
        for i,p in enumerate(self.pairs):
            left,right = self.entries[2*i:2*i+2]
            check((left.parent,right.parent) == (p.first,p.second),"swapped identity")
            yield p,self.parts(p,left),self.parts(p,right)

    def parts(self,pair,e):
        data = self.load(e)
        a,b,c,d = geometry(e.parent,pair)
        return data[4*a:4*b], data[4*b:4*c], data[4*c:4*d]

    def bind(self):
        out = defaultdict(list)
        def add(name, value):
            out[name].append(sha256(value).hexdigest())
        for pair,left,right in self.pairs_in_order():
            for (opening,common,y),donor in ((left,right[0]),(right,left[0])):
                check(len(opening)==len(donor)==4*pair.exchanged and len(common)==4*GUARD
                      and len(y)==4*TARGETS, "crop geometry")
                for name,x in (("opening",opening),("common",common),("target",y),
                               ("neural",common[-4*3840:]),("intact",opening+common),
                               ("donor",donor+common)):
                    add(name,x)
        check(len(out)==6 and set(out["intact"]).isdisjoint(out["donor"]), "duplicate view")
        unique(out)
        return digest(dict(protocol=PLAN,metadata=AUDIT,inputs=dict(out)))
