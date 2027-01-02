"""Frozen commitments and independent expectations for the aggregate replay receipt."""
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DESIGN = "e78259fea2911836e2996d4ba203c016e0c922f76f66b44fc103e21f8a94e1b4"
FROZEN = "2b806e495cf4040b672b5ad4752442e03fac19e9a497198be4ece95b2b34ddd3"
FILES = ("short_index/DESIGN.md", "short_index/index.cpp", "short_index/__init__.py",
         "suffix_native/build.py", "confirmation_training/binding.py",
         "backoff_state/table.py", "backoff_shared/table.py")
RESULT = {
    "backoff_state": "95233e82803a5dc6ed2d749cf9ebc70291dc45ae9ecacbc2ab54b2204db2b98b",
    "backoff_shared": "9428bba6bc7bb89b90e02a8a343a67aa88912eca668acde22216d8b1747fcbe3",
}
CXX = ("g++", "-std=c++17", "-O3", "-DNDEBUG", "-Wall", "-Wextra", "-Werror", "-pedantic")
PINS = dict(expected="6f61ff6cc9ba85143cf30bb63c13df01642e31c53b6d2bff967773f0216498b0",
            receipt="c63a07ffe0aa23d3329bb2d31abacacff4afd56c0876deb1e5c065f7d7afe8a0",
            source="fafb4781809b22d609156bfe9491625212d00adaf46b5e02966bb81e24290335",
            keyed="7a389cbb4ad5d81ad0f28232e93bcc671b04c53e7641a634f60b8f01d539769b")


def require(value, why):
    if not value:
        raise ValueError(why)


def encode(d):
    return (json.dumps(d, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()


def payload(p):
    require(p.is_file() and not p.is_symlink(), "regular file required")
    return p.read_bytes()


def digest(path):
    return sha256(payload(path)).hexdigest()


def implementation():
    return sha256("".join(digest(HERE/(k+".py")) for k in ("__init__", "trace", "run", "shared")).encode()).hexdigest()


def source(name):
    require(name in RESULT and digest(HERE/"DESIGN.md")==DESIGN, "wrong replay protocol")
    require(sha256("".join(digest(HERE.parent/p) for p in FILES).encode()).hexdigest()==FROZEN,
            "changed dependencies")
    path = HERE.parent/name/"result.json"
    if name == "backoff_state":
        from backoff_state.table import verify
    else:
        from backoff_shared.table import verify
    return verify(path, RESULT[name])


def memory(n):
    # Reference stores the prefill plus sorted u64 keys and u32 successor positions.
    return dict(reference_arrays=4*n+12*sum(n-j for j in (1,2,3)),
                compact_arrays=8388608, compact_control=8, compact_output=108)


def expected(n, texts, queries, full, crop=None):
    out = dict(build_pairs=texts, prefill_ids=n*texts, appends=256*texts,
               cursor_checks=257*texts, closed=256*texts-queries, reference_queries=queries,
               compact_queries=queries, scan_checks=queries, ordered_checks=queries)
    for label, votes in (("full", full), ("crop", crop)):
        if votes is None:
            continue
        if label=="crop":
            out["reference_crops"] = queries
            for k in ("compact_queries", "scan_checks", "ordered_checks"):
                out[k] += queries
        for j, v in enumerate(votes,1):
            out[f"{label}_votes_{j}"] = v
    return out


def record(name, old, build):
    require(type(build) is dict and set(build)=={"compiler","library"}
            and all(type(h) is str and len(h)==64 and set(h)<=set("0123456789abcdef")
                    and len(set(h))>1 for h in build.values()), "invalid build commitments")
    if name=="backoff_state":
        n = 524032
        activity = old["activity"]["all"]
        def votes(k):
            return [x["votes"] for x in activity["views"][k]["keys"]]
        streams = {k: expected(n,40,activity["eligible"],votes(k),votes("buffer"))
                   for k in ("intact","exchange")}
        inputs = PINS
    else:
        require(name=="backoff_shared", "unknown replay")
        n = 3840
        w = old["work"]
        streams = {"shared": expected(n,16,w["misses"],[w[f"votes_{j}"] for j in (1,2,3)])}
        inputs = dict(shared_stages=old["parent"], panel=old["panel"])
    return dict(version="short-index-replay-v1", step=11778, width=n+256, split="development",
                design=DESIGN, dependencies=FROZEN, implementation=implementation(),
                parent=name, parent_program=old["implementation"], inputs=inputs,
                reproduced_sha256=RESULT[name], compiler_builds=1, build=build,
                storage_bytes=memory(n), streams=streams)
