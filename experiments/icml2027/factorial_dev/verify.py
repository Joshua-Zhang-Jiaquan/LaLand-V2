"""Cross-check all public simple effects and reconstruct the factorial point estimates."""

from pathlib import Path
import argparse
import hashlib
import json
import math

from .effects import DRAWS, FULL, check, design

FIELDS = {
    "long_nll": ("language", "long_nll"),
    "short_nll": ("language", "short_nll"),
    "context_benefit": ("language", "change_in_context_benefit"),
    "exact": ("linked", "learned_exact"),
    "linked_nll": ("linked", "learned_causal_nll"),
    "probe_net": ("single_key", "net"),
}


def blind_read(path):
    return json.loads(path.read_bytes())


def match(a, b):
    check(math.isclose(a, b, rel_tol=0, abs_tol=1e-9), "different aggregate")


def verify(path, *, full):
    p = blind_read(path)
    cells, terms = design(full)
    check(
        p["version"] == "screen-factorial-v1"
        and p["split"] == "development"
        and p["seed"] == 42
        and p["exploratory"] is True
        and p["axes"] == list(FULL if full else FULL[1:])
        and p["coefficients"] == terms
        and p["resamples"] == DRAWS
        and set(p["steps"]) == {"128", "256", "384", "512", "alarm"},
        "wrong factorial",
    )
    check([m["slot"] for m in p["members"]] == list(cells), "missing or reordered arm")
    arms = {}
    for member in p["members"]:
        n = member["slot"]
        (report,) = path.parent.glob(f"s{n}-*-s42.json")
        raw = report.read_bytes()
        record = json.loads(raw)
        check(
            record["split"] == "development"
            and record["step"] == 512
            and record["seed"] == 42
            and record["status"] == "complete"
            and member["bits"] == list(cells[n])
            and member["checkpoint"] == record["checkpoint"]
            and member["report"] == hashlib.sha256(raw).hexdigest(),
            "different arm receipt",
        )
        arms[n] = member
    checked = 0
    # Every corner is connected by single-factor edges. Recover scores relative to
    # the first cell, since every coefficient vector sums to zero.
    relative = {}
    for term in terms:
        if "-" not in term:
            continue
        _, a, b = term.split("-")
        source = blind_read(path.parent / f"trajectory-{a}-{b}.json")
        check(
            source["first_report"] == arms[int(a)]["report"]
            and source["second_report"] == arms[int(b)]["report"]
            and source["split"] == "development"
            and source["seed"] == 42
            and source["draws"] == DRAWS,
            "unmatched trajectory",
        )
        for src, idx in (("first", int(a)), ("second", int(b))):
            alarm = source["first_clock"][src]
            check(
                arms[idx]["first_clock"] == dict(step=alarm["step"], hours=alarm["hours"]),
                "different first alarm",
            )
        for step, stats in p["steps"].items():
            if step == "alarm":
                raw = source["first_clock"]["effects"]
            elif step == "512":
                raw = source["endpoint"]
            else:
                raw = {"language": source["common"][step]["first_minus_second"]}
            expected = (
                set(FIELDS)
                if step in ("512", "alarm")
                else {"long_nll", "short_nll", "context_benefit"}
            )
            check(set(stats) == expected, "unregistered metrics")
            for metric, items in stats.items():
                group, key = FIELDS[metric]
                check(set(items) == set(terms), "missing contrasts")
                point = items[term]
                ref = raw[group][key]
                match(point["estimate"], ref["estimate"])
                for x, y in zip(point["ci95"], ref["ci95"], strict=True):
                    match(x, y)
                relative.setdefault((step, metric), []).append((int(a), int(b), ref["estimate"]))
                checked += 1
    estimates = 0
    for (step, metric), edges in relative.items():
        v = {next(iter(cells)): 0.0}
        for _ in cells:
            for a, b, d in edges:
                if b in v:
                    v[a] = v[b] + d
        check(set(v) == set(cells), "disconnected factorial")
        for a, b, d in edges:
            match(v[a] - v[b], d)
        for term, coeff in terms.items():
            r = p["steps"][step][metric][term]
            match(sum(w * v[n] for w, n in zip(coeff, cells, strict=True)), r["estimate"])
            lo, hi = r["ci95"]
            check(math.isfinite(lo) and math.isfinite(hi) and lo <= hi, "invalid interval")
            estimates += 1
    return dict(edges_with_intervals=checked, point_estimates=estimates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aggregate", type=Path)
    parser.add_argument("--full", action="store_true")
    a = parser.parse_args()
    print(json.dumps(verify(a.aggregate, full=a.full)))
