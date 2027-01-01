"""Reduce completed rechecks. A private report must have a separately verified receipt."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from diagnostic_summary import PAIR, validate_arithmetic
from generated_device.bundle import _blob

from . import checks, settings
from .entry import canonical, require, pin


def _group(cells, key):
    values = [v[key] for v in cells]
    return dict(exact=sum(x["hash_equal"] for x in values),
                max_abs=max(x["max_abs"] for x in values),
                max_fraction=max(x["max_fraction"] for x in values))


def project(report, digest):
    """Rank counts for repeatability and totals per tensor category. Exposes no labels."""
    require(pin(digest) and sha256(canonical(report) + b"\n").hexdigest() == digest,
            "unverified complete report")
    summary = checks.validate(report)
    proof = report["stability"]
    by_op = {}
    for name in checks.STUDIES:
        for mode in checks.POLICIES if name in checks.ATTN else checks.POLICIES[:2]:
            all_cells = [r["vjp"]["cases"][name][mode] for r in proof["preflight"]]
            cells = [c for c in all_cells if c["status"] == "ok"]
            by_op[name + " " + mode] = dict(
                ranks=len(cells), backends=sorted({c["backends"][0] for c in cells}),
                repeated={k: _group(cells, k) for k in checks.CHANNEL} if cells else {},
                cross={k: _group([c["vs_default"] for c in cells], k)
                       for k in checks.CHANNEL} if mode != "default" and cells else {},
            )
    for key in checks.SCAN:
        cells = [r["scans"][key] for r in proof["preflight"]]
        by_op[key] = dict(ranks=len(cells), backends=[],
                          repeated={k: _group(cells, k) for k in checks.CHANNEL}, cross={})
    by_pair = {}
    for pair in checks.PAIRS:
        out = by_pair[pair] = {}
        for key in checks.KEYS:
            rows = [r[pair][key] for r in proof["witnesses"] if key in r[pair]]
            out[key] = dict(
                inventories=len(rows), exact=sum(x["exact"] for x in rows),
                elements=sum(x["elements"] for x in rows),
                different=sum(x["different_elements"] for x in rows),
                violations=sum(x["violations"] for x in rows),
                max_abs=max(x["max_abs"] for x in rows),
                max_fraction=max(x["max_fraction"] for x in rows),
                error_l2=max(x["error_l2"] for x in rows),
            )
    return dict(version="strict-aggregates-v1", report=digest,
                summary=sha256(canonical(summary)).hexdigest(), policy=proof["settings"],
                operators=by_op, comparisons=by_pair)


def _counts(d, n):
    checks._keys(d, ("exact", "max_abs", "max_fraction"))
    checks._finite(d["max_abs"], d["max_fraction"])
    require(type(d["exact"]) is int and 0 <= d["exact"] <= n
            and (d["exact"] < n or d["max_abs"] == d["max_fraction"] == 0),
            "unexpected operator bounds")


def verify(d, summary):
    checks._keys(d, ("version", "report", "summary", "policy", "operators", "comparisons"))
    validate_arithmetic(summary)
    require(d["version"] == "strict-aggregates-v1" and pin(d["report"])
            and d["summary"] == sha256(canonical(summary)).hexdigest(), "summary mismatch")
    settings.validate(d["policy"])
    names = [k + " " + mode for k in checks.STUDIES for mode in (
        checks.POLICIES if k in checks.ATTN else checks.POLICIES[:2])]
    checks._keys(d["operators"], names + list(checks.SCAN))
    for name, item in d["operators"].items():
        checks._keys(item, ("ranks", "backends", "repeated", "cross"))
        scan = name in checks.SCAN
        mode = name.split()[-1]
        n = item["ranks"]
        require(type(n) is int and 0 <= n <= 8 and (n == 8 or mode == "deterministic_math"),
                "operator coverage")
        seen = item["backends"]
        require(type(seen) is list and sorted(set(seen)) == seen
                and set(seen) <= {"unknown", "flash", "efficient", "cudnn", "decomposed", "page_read"}
                and ((not seen) if scan or not n else 1 <= len(seen) <= n), "unknown backend")
        checks._keys(item["repeated"], checks.CHANNEL if n else ())
        checks._keys(item["cross"], checks.CHANNEL if n and not scan and mode != "default" else ())
        for group in ("repeated", "cross"):
            for row in item[group].values():
                _counts(row, n)
                require(group == "cross" or (not scan and mode != "deterministic")
                        or row["exact"] == 8, "required repeatability lost")
    checks._keys(d["comparisons"], PAIR)
    for pair, items in d["comparisons"].items():
        checks._keys(items, checks.KEYS)
        for key, row in items.items():
            counts = ("inventories", "exact", "elements", "different", "violations")
            metrics = ("max_abs", "max_fraction", "error_l2")
            checks._keys(row, counts + metrics)
            checks._finite(*(row[k] for k in metrics))
            n = 8 if key == "local" else 1
            size = {"weights": 200795843, "moments": 401054323}.get(key, 200527043)
            require(all(type(row[k]) is int for k in counts)
                    and row["inventories"] == n and row["elements"] == n * size
                    and 0 <= row["exact"] <= n
                    and 0 <= row["violations"] <= row["different"] <= n * size
                    and (row["different"] == 0) == (row["exact"] == n)
                    and (row["violations"] > 0) == (row["max_fraction"] > 1)
                    and row["max_abs"] <= row["error_l2"] * (1 + 1e-11)
                    and (row["different"] or row["max_abs"] == row["max_fraction"] == 0),
                    "inventory totals")
        expect = dict(exact=all(x["different"] == 0 for x in items.values()),
                      passed=all(not x["violations"] for x in items.values()),
                      max_abs=max(x["max_abs"] for x in items.values()),
                      max_fraction=max(x["max_fraction"] for x in items.values()))
        require(canonical(expect) == canonical(summary["comparisons"][pair]["tensors"]),
                "changed tensor outcome")


def table(d, summary):
    verify(d, summary)
    s = d["policy"]
    lines = ["# Repeating the same gradient calculation", "",
             "[Protocol](DESIGN.md) · [Isolated cases](../isolated_vjp/DESIGN.md)", "",
             f"Both paths requested deterministic algorithms, cuBLAS workspace {s['workspace']}, "
             f"and FP32 matrix precision {s['gemm']}. CUDA {s['cuda']}. "
             "All rows use generated operands. Each supported case ran three times per rank.", "",
             "| Operator and mode | Backend seen | Ranks | Forward exact | Backward exact | "
             "Backward error / limit | Backward vs default, exact |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for name, cell in sorted(d["operators"].items()):
        n, y, z = cell["ranks"], cell["repeated"], cell["cross"]
        desc = ", ".join(cell["backends"]) or "—"
        fields = [name, desc, str(n)]
        fields.extend([str(y[k]["exact"]) if y else "—" for k in checks.CHANNEL])
        fields.extend([f"{y['backward']['max_fraction']:.6g}" if y else "—",
                       str(z["backward"]["exact"]) if z else "—"])
        lines.append("| " + " | ".join(fields) + " |")
    lines += ["", "The scan labels 128, 129 and 257 are prefix lengths in the recurrence. "
              "Exact counts give the number of ranks whose repeated outputs matched byte for byte. "
              "The final column compares the first repetition in each mode with the default. "
              "A difference between modes can be repeatable. These probes cannot establish the "
              "source of a previous full-model discrepancy.", "",
              "## All five paired checks", "",
              "| Comparison | Inventory | Exact | Elements | Different | Outside limit | "
              "Max error / limit | Largest error norm |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for pair, label in PAIR.items():
        for key in checks.KEYS:
            r = d["comparisons"][pair][key]
            lines.append(f"| {label} | {key} | {r['exact']}/{r['inventories']} | "
                         f"{r['elements']:,} | {r['different']:,} | {r['violations']:,} | "
                         f"{r['max_fraction']:.6g} | {r['error_l2']:.6g} |")
    lines += ["", "Local gradients are compared separately across eight independent first rows. "
              "For synchronized state a single complete copy per comparison suffices after exact "
              "replica agreement. The norm is the largest Euclidean error over those inventories. "
              "Different counts include changes in signed zero. Repeated observations and "
              "categories overlap. No optimizer step qualifies as training."]
    return "\n".join(lines)


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("path", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--arithmetic", type=Path)
    p.add_argument("--arithmetic-sha256")
    a = p.parse_args()
    require(bool(a.arithmetic) == bool(a.arithmetic_sha256), "missing summary pin")
    if a.arithmetic:
        from diagnostic_summary import load
        raw = a.path.read_bytes()
        require(sha256(raw).hexdigest() == a.sha256, "changed projection")
        print(table(json.loads(raw), load(a.arithmetic, a.arithmetic_sha256)))
    else:
        report, proof = _blob(a.path)
        require(proof == a.sha256, "changed private report")
        print(canonical(project(report, proof)).decode())
