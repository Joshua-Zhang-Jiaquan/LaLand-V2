"""CPU verification of matched causal-decoder costs and numerical discrepancies."""

from pathlib import Path
from statistics import median
import math

from restart_audit import check, digest, file_hash, read
from read_time_131 import verify_record, ORDERS, CONFIG, PREFIX, ACCEPT, CHECKPOINT

HERE = Path(__file__).resolve().parent
OLD = "10a56e32c12873bd3352c410c939f0e6f488f5bf7c8a413ef9a3121b471c0a86"
DESIGN = "14aaf0ab7eedafd5759084198fee64793339ad055c9c0458355e6e88ed69c545"
SESSION = "4ef2e93c153d5fb1de1c154620e0bdf8a743250a12bc0afd0a053db26c11e3db"
VIEWS = dict(A="A", B="A", C="D", D="D")
CACHED = ("B", "D")
RATIOS = ("AB", "CD")
TIMES = ("prefill", "first", "through_first", "decode", "total")
CORE_FILES = ("__init__.py", "audit.py", "run.py")


def source():
    return {x: file_hash(HERE / x) for x in CORE_FILES} | {
        x: file_hash(HERE.parent / x)
        for x in (
            "read_incremental/__init__.py",
            "incremental_ar/reader.py",
            "read_time_131/__init__.py",
            "read_time_131/run.py",
            "dual_greedy/f2.py",
            "dual_greedy/__init__.py",
            "suffix_cache/oracle.py",
        )
    }


def prior():
    check(
        file_hash(HERE / "DESIGN.md") == DESIGN
        and file_hash(HERE.parent / "read_incremental" / "__init__.py") == SESSION,
        "implementation changed",
    )
    p = read(HERE.parent / "read_time_131" / "trained-11394.json", OLD)
    verify_record(p)
    return p["observed"]


def check_unit(letter, spec, previous):
    source_path = VIEWS[letter]
    width, n = CONFIG[source_path]
    cached = letter in CACHED
    work = dict(
        neural_prefix=width,
        lexical_prefix=PREFIX,
        queries_per_block=n,
        layers=28,
        blocks=2,
        commits=2,
        accepted=64,
        body_positions_per_layer=64 if cached else 2048,
        pointer_positions=2048,
        vocab_positions=64,
        block_kv_bytes=0,
        block_kv_peak_bytes=2 * 28 * 2 * 79 * 64 * 2 if cached else 0,
    )
    check(
        len(spec) == 2 and digest(work) == digest(spec["work"]), "invalid cost counts"
    )
    sig = spec["observed"]
    old = previous[source_path]
    check(
        set(sig) == set(old)
        and all(
            sig[k] == v
            for k, v in old.items()
            if k not in ("signature", "posterior_nll")
        )
        and math.isfinite(sig["posterior_nll"])
        and sig["posterior_nll"] >= 0
        and len(sig["signature"]) == 64
        and not (set(sig["signature"]) - set("0123456789abcdef")),
        "invalid work signature",
    )
    if not cached:
        check(digest(sig) == digest(old), "changed historical reference")


def expand(row):
    check(
        type(row) is list
        and len(row) == 3
        and all(type(n) is int and 0 < n < 10**13 for n in row),
        "invalid time",
    )
    a, b, c = row
    return dict(prefill=a, first=b, through_first=a + b, decode=b + c, total=a + b + c)


def summarize(seen, events, previous):
    check(tuple(sorted(seen)) == tuple("ABCD") and len(events) == 4, "incomplete run")
    for k, s in seen.items():
        check_unit(k, s, previous)
    times = {name: [] for name in ("cpu", "wall")}
    for t, order in zip(events, ORDERS, strict=True):
        check(len(t) == 4 and [r["path"] for r in t] == list(order), "unbalanced run")
        for r in t:
            check(
                set(r) == {"path", "witness", "cpu", "wall"}
                and r["witness"] == digest(seen[r["path"]]),
                "changed forced prediction",
            )
        for name in times:
            times[name].append({r["path"]: expand(r[name]) for r in t})
    out = {}
    for name, blocks in times.items():
        ns = {
            k: {part: median([t[k][part] for t in blocks]) for part in TIMES}
            for k in VIEWS
        }
        ratios = {}
        for older, newer in RATIOS:
            u = {}
            for tag in TIMES:
                r = [t[older][tag] / t[newer][tag] for t in blocks]
                u[tag] = dict(
                    values=r, median=median(r), minimum=min(r), maximum=max(r)
                )
            ratios[older + newer] = u
        out[name] = dict(median_ns=ns, ratios=ratios)
    return out


def check_audit(verify, seen):
    check(set(verify) == {"repeat", "clean"}, "missing fixture")
    for mode, r in verify.items():
        check(set(r) == {"AB", "CD"}, "missing width")
        for pair, t in r.items():
            check(
                t["targets"] == 64 and set(t["means"]) == {"native", "incremental"},
                "invalid checks",
            )
            for key in (
                "greedy_changes",
                "base_changes",
                "different_logits",
                "pointer_support_changes",
                "changed_decisions",
            ):
                check(type(t[key]) is int and 0 <= t[key] <= 64, "invalid counts")
            check(t["changed_decisions"] >= t["greedy_changes"], "greedy count")
            for key in (
                "max_logit",
                "max_base_tv",
                "max_posterior_tv",
                "max_forced_base_delta",
                "max_forced_posterior_delta",
                "max_probability_delta",
                "max_pointer_delta",
                "max_pointer_gate_delta",
            ):
                v = t[key]
                check(
                    type(v) in (float, int)
                    and 0 <= v < math.inf
                    and (
                        v <= 1 + 1e-12
                        or key
                        in (
                            "max_logit",
                            "max_forced_base_delta",
                            "max_forced_posterior_delta",
                        )
                    ),
                    "invalid discrepancy",
                )
            for key, k in zip(("native", "incremental"), pair, strict=True):
                s = t["means"][key]
                check(
                    set(s) == {"base", "posterior"}
                    and all(math.isfinite(z) and z >= 0 for z in s.values()),
                    "invalid loss",
                )
                if mode == "repeat":
                    check(
                        s["posterior"] == seen[k]["observed"]["posterior_nll"],
                        "different trial",
                    )
                else:
                    check(s["base"] == s["posterior"], "unexpected lexical match")


def verify(record):
    check(
        record["version"] == "incremental-time-v1"
        and record["step"] == 11394
        and record["seed"] == 42
        and record["checkpoint"] == CHECKPOINT
        and record["parent"] == OLD
        and record["design"] == DESIGN
        and record["files"] == source()
        and record["threads"] == record["batch"] == 1
        and record["device"] == "cpu"
        and record["input_commitments"]
        == dict(
            repeat="005b9a81009c731b934b0861159b6f7db84669973232cf6eb8e71dcb78fa7bbb",
            clean="bd360fa79e4908f3d6fb9a33c9c16da10afcec94c7e0afa2849914c40d255414",
        )
        and record["precision"] == "BF16"
        and record["split"] == "generated",
        "wrong capture",
    )
    result = summarize(record["observed"], record["events"], prior())
    check_audit(record["numerics"], record["observed"])
    check(digest(record["report"]) == digest(result), "modified totals")
    return result
