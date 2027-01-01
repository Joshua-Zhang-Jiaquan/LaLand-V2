"""Generated 16K workloads, clock arithmetic and source checks. Standard library only."""
from pathlib import Path
from random import Random
from statistics import median
import re

from endpoint_correction import snapshot
from restart_audit import check, digest, file_hash

HERE = Path(__file__).resolve().parent
PLAN = "94f8eac9e2edffc1e68593a8e0c5c12d7b6267cf09c27df266411ce5dc0e9a44"
BOUNDARY = "e3b64b76268eebe4867c5109e8d5212e091ad61f9071829bb5876db4a9c54623"
CHECKPOINT = "1b8ba7e38e901de706ecb6e195def900448269bbdb3c4d4db685cbd8920559a5"
UPSTREAM = "5238405fa7fba69e1eb96003f3850a7c33a4ba47533e2d77370c7ef9da224595"
SOURCES = ("first_read/score.py", "historical_reader/__init__.py", "historical_reader/files.json",
           "read_time_131/run.py", "reader_cost/__init__.py", "endpoint_correction/__init__.py",
           "distant_sums/reader.py", "distant_sums/custody.py", "architecture/network.py",
           "architecture/copy_read.py", "cycle_two/model.py", "cycle_two/reader.py",
           "cycle_three/alignment.py", "cycle_three/model.py", "../hl-block200/model.py")
PREFIX, ACCEPT = 16128, 8
CASES = ("repeat", "absent")
ROUNDS = {"L": 2, "S": 1}
ORDERS = (("repeat", "LS"), ("absent", "SL"), ("absent", "LS"), ("repeat", "SL"),
          ("repeat", "SL"), ("absent", "LS"), ("absent", "SL"), ("repeat", "LS"))
CLOCKS = ("cpu", "wall")
PHASES = ("prefill", "proposal", "first", "later", "through_first", "total")


def fixture(case, vocab=8192):
    check(case in CASES and type(vocab) is int and vocab > 16, "unknown fixture")
    rng = Random(42)
    x = [rng.randrange(16, vocab) for _ in range(PREFIX)]
    x[-16:] = range(16)
    if case == "repeat":
        x[32:48] = x[-16:]
    return x, x[48:48+ACCEPT]


def provenance():
    check(file_hash(HERE / "DESIGN.md") == PLAN and
          digest({p: file_hash(HERE.parent / p) for p in SOURCES}) == UPSTREAM, "source changed")
    ref = snapshot("F2", BOUNDARY)
    check(ref["checkpoint"] == CHECKPOINT, "changed checkpoint")
    return dict(version=1, seed=42, step=11778, positions=10**10, boundary=BOUNDARY,
                checkpoint=CHECKPOINT, sidecar=ref["sidecars"]["current"], plan=PLAN,
                upstream=UPSTREAM, code={k: file_hash(HERE/k) for k in ("__init__.py", "run.py")},
                generated={k: digest(fixture(k)) for k in CASES}, prefix=PREFIX, accepted=ACCEPT,
                precision="cpu-bf16-autocast-no-cache", batch=1, threads=1)


def phases(d):
    check(type(d) is list and len(d) == 4 and all(type(t) is int and t > 0 for t in d),
          "invalid request clock")
    return dict(zip(PHASES, (*d, sum(d[:3]), sum(d)), strict=True))


def spread(x):
    return dict(median=median(x), minimum=min(x), maximum=max(x))


def summarize(rows):
    result = {}
    for group in ("all", *CASES):
        result[group] = {}
        for clock in CLOCKS:
            records = [{r["key"]: phases(r[clock]) for r in pair["runs"]} for pair in rows
                       if group == "all" or pair["case"] == group]
            out = {}
            for phase in PHASES:
                left = [r["L"][phase] for r in records]
                right = [r["S"][phase] for r in records]
                out[phase] = dict(live_ns=median(left), single_ns=median(right),
                                  ratio=spread([a/b for a, b in zip(left, right, strict=True)]),
                                  delta_ns=spread([a-b for a, b in zip(left, right, strict=True)]))
            result[group][clock] = out
    return result


def verify(record):
    check(set(record) == {"identity", "runtime", "controls", "pairs", "summary"}
          and digest(record["identity"]) == digest(provenance()), "changed timing identity")
    runtime = record["runtime"]
    check(set(runtime) == {"python", "torch", "cpu_capability"}
          and all(type(v) is str and v for v in runtime.values()), "missing runtime")
    controls = record["controls"]
    check(set(controls) == set(CASES), "fixture coverage")
    for case in CASES:
        check(set(controls[case]) == set(ROUNDS), "condition coverage")
        for k, n in ROUNDS.items():
            sig = controls[case][k]["signature"]
            expected = dict(signature=sig, explicit=sig, prefill_queries=0, queries=n, readers=1)
            check(type(sig) is str and re.fullmatch("[0-9a-f]{64}", sig)
                  and digest(controls[case][k]) == digest(expected), "execution control")
    pairs = record["pairs"]
    check(type(pairs) is list and len(pairs) == len(ORDERS), "incomplete pairs")
    for pair, (case, order) in zip(pairs, ORDERS, strict=True):
        check(set(pair) == {"case", "runs"} and pair["case"] == case
              and type(pair["runs"]) is list and len(pair["runs"]) == 2, "fixture order")
        for r, k in zip(pair["runs"], order, strict=True):
            check(set(r) == {"key", "signature", *CLOCKS} and r["key"] == k
                  and r["signature"] == controls[case][k]["signature"], "request mismatch")
    check(digest(record["summary"]) == digest(summarize(pairs)), "changed ratio or delta")
    return record
