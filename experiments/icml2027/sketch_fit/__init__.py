"""Verify the actual frozen training-side aggregate. Individual traces and parameters stay private."""

from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
PIN = "2805055a35a59dad8fe65211799d4a41556dc6c00948c544d65b49da75443972"
SOURCE = "0d901b3c446a5584976272898702ca6697bbfe67ac5ee92a20afe83a1692630f"
FITS = ("L", "S", "S_even", "S_odd", "F", "R")
ARMS = ("L", "S", "F", "R")
POSTINGS = dict(L=32, S=64, F=96, R=96)
LIMIT = 2.**-19


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def canonical(content):
    return (json.dumps(content, allow_nan=False, sort_keys=True, separators=(",", ":"))+"\n").encode()


def file_hash(path):
    return digest((ROOT.parent/path).read_bytes())


def match_tag(value):
    return type(value) is str and re.fullmatch("[a-f0-9]{64}", value) is not None


def integer(x, maximum, minimum=0):
    return type(x) is int and minimum <= x <= maximum


def metric(x):
    return type(x) in (float, int) and isfinite(x) and x >= 0


def check_sources(data):
    require(data["key"] == "frozen" and data["code"] == SOURCE, "wrong study")
    v = data["body"]
    meta = v["meta"]
    require(digest(canonical(meta)) == v["code"] == SOURCE, "changed training implementation")
    packages = ("sketch_clock", "sketch_index", "sketch_law", "sketch_report", "sketch_trial")
    files = sorted(p.relative_to(ROOT.parent) for package in packages
                   for p in (ROOT.parent/package).iterdir() if p.is_file() and p.suffix in (".py", ".cpp"))
    sources = "".join(f"{file_hash(p)}  {p}\n" for p in files).encode()
    require(digest(sources) == meta["primary"]
            and file_hash("sketch_shards/__init__.py") == meta["shards"]
            and file_hash("sketch_trial/DESIGN.md") == meta["training"], "source digest")
    require(all(match_tag(v[k]) for k in ("fit_source", "validation_source", "coefficients",
                                         "transform", "validation_records"))
            and v["fit_source"] != v["validation_source"], "incomplete receipts")
    return v


def check_fits(v):
    params, batches = v["details"], v["batches"]
    require(set(params) == set(FITS) and set(batches) == {"LS", "FR"}, "incomplete fits")
    for tag, batch in batches.items():
        require(set(batch["candidates"]) == set(tag) and batch["transform"] == v["transform"]
                and match_tag(batch["inputs"]) and integer(batch["changes"], 49152), "wrong pair")
    first = batches["FR"]["first"]
    require(batches["LS"]["changes"] == 0 and batches["LS"]["first"] is None
            and set(first) == {"S_even", "S_odd"} and all(map(match_tag, first.values()))
            and first["S_even"] != first["S_odd"], "invalid fold binding")
    for k, r in params.items():
        rows = 192 if k in ARMS else 96
        n = rows*256
        require((r["rows"], r["positions"], r["parameters"]) == (rows, n, 40)
                and integer(r["candidates"], n*(POSTINGS[k[0]]+15), 15*n)
                and all(type(r[j]) is int for j in ("iterations", "evaluations"))
                and 0 <= r["iterations"] <= r["evaluations"] and r["evaluations"] > 0
                and match_tag(r["coefficients"]), "invalid fit")
        require(integer(r["adjusted"], n) and 0 <= r["maximum_adjustment"] <= LIMIT
                and all(metric(r[f]) for f in ("infinity_norm", "loss", "penalized"))
                and r["loss"] <= r["penalized"], "invalid objective or probability repair")
        if k in ARMS:
            pair = batches["LS" if k in ("L", "S") else "FR"]
            require(r["candidates"] == pair["candidates"][k], "proposal count drift")
    require(sum(params[k]["candidates"] for k in first) == params["S"]["candidates"],
            "incomplete S folds")

def check_validation(v):
    val = v["validation"]
    n = 48*256
    summary, scores = val["controls"], val["readers"]
    require((val["documents"], val["targets"], summary["answers"]) == (48, n, n)
            and integer(summary["changed_addresses"], n) and set(summary["controls"]) == set(ARMS)
            and set(scores) == {"native", *ARMS}, "incomplete training validation")
    for k, r in scores.items():
        require(metric(r["nll"]) and integer(r["hits"], n) and r["accuracy"] == r["hits"]/n
                and integer(r["wins"], r["hits"]) and integer(r["regressions"], n-r["hits"])
                and r["hits"] == scores["native"]["hits"] + r["wins"] - r["regressions"],
                "invalid accuracy or hit accounting")
    require(scores["native"]["wins"] == scores["native"]["regressions"] == 0, "native changed")
    for k, c in summary["controls"].items():
        require(all(integer(c[f], n*POSTINGS[k]) for f in ("postings", "unique", "distinct"))
                and c["distinct"] <= c["unique"] <= c["postings"]
                and integer(c["maximum_candidates"], POSTINGS[k]+15, 15)
                and integer(c["candidates"], n*c["maximum_candidates"], n*15)
                and c["index_bytes"] == 7424072, "reader work")
        require(all(integer(c[f], n) for f in ("probability_repairs", "native_ties", "rounding_changes",
                                              "zero_clipped", "clipped"))
                and c["native_ties"]+c["rounding_changes"] <= n
                and 0 <= c["maximum_repair"] <= LIMIT and 0 <= c["maximum_loss_error"] <= 2.e-6,
                "precision control")


def verify(data):
    v = check_sources(data)
    check_fits(v)
    check_validation(v)
    return v


def load():
    raw = (ROOT/"frozen.json").read_bytes()
    require(digest(raw) == PIN, "frozen file changed")
    data = json.loads(raw)
    require(canonical(data) == raw, "noncanonical serialization")
    return verify(data)
