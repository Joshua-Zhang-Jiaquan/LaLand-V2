"""Deterministic Jensen bounds from two already public step-10882 summaries."""

from hashlib import sha256
import json
from math import exp, fsum, isclose, log
from pathlib import Path

from . import BUFFER

PINS = {
    "dual_history": "b5514910505b41f0f86214fed394144f8a8f78bb0bd9482d03feddce40a3f382",
    "strict_compare": "659a2a076f2fb2b983dfec0836408149a399f9c5bc7edc45a15f50210b6c78bd",
}


def gain(x, y):
    """Guard gain given two equal-prior gains on the same 256-token recipient."""
    r = 1 - BUFFER
    terms = (log(1 - 2 * r), log(r) + 256 * x, log(r) + 256 * y)
    m = max(terms)
    return (m + log(fsum(exp(z - m) for z in terms))) / 256


def _read(name):
    p = Path(__file__).resolve().parents[1] / name / "evidence" / "step-10882.json"
    raw = p.read_bytes()
    if sha256(raw).hexdigest() != PINS[name]:
        raise ValueError("changed public record")
    return json.loads(raw)


def bounds():
    d, s = map(_read, PINS)
    tables = [x["results"][0]["comparisons"] for x in (d, s)]
    counts = dict(en=3, math=33)
    if not (
        s["parent"] == PINS["dual_history"]
        and s["original_order"] == d["posting_order"]
        and s["cache"] == d["cache_131"]
        and tables[0]["recipient_risk"] == tables[1]["original_risk"]
        and all(
            t["cluster_counts"] == counts and t["parents"] == 72 and t["targets"] == 72 * 256
            for t in tables
        )
    ):
        raise ValueError("incompatible original comparisons")
    result = {}
    for name in ("neural65", "neural131"):
        x, y = [t["scores"][name]["over_buffer"] for t in tables]
        for entry in (x, y):
            mean = fsum(n * entry["by_domain"][d] for d, n in counts.items()) / 36
            if not isclose(mean, entry["mean"], abs_tol=1e-12):
                raise ValueError("different domain weights")
        lo = fsum(n * gain(x["by_domain"][k], y["by_domain"][k]) for k, n in counts.items()) / 36
        hi = -gain(*(-t["recipient_risk"][name]["mean_positive_increase"] for t in tables))
        result[name] = dict(mean_gain_lower=lo, mean_positive_increase_upper=hi)
    return result


if __name__ == "__main__":
    print(json.dumps(bounds(), sort_keys=True, indent=2, allow_nan=False))
