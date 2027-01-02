"""Build the anonymous contextual comparison from the public 16K aggregate.

The paired bootstrap limits and sign-flip probabilities come from the frozen
report. No private document or prediction arrays enter this replay.
"""

from hashlib import sha256
import json
from math import fsum, isclose, isfinite
import sys

from cycle_four_records import BASE, ROOT, need

sys.path.insert(0, str(BASE))
try:
    from context_trial import report
finally:
    sys.path.pop(0)


TEX = ROOT / "results/context.tex"
TEMPLATE = ROOT / "context_template.tex"
TRIAL = "context_trial/result.json"
SOURCES = {TRIAL: "b0af748d8fc1810f57c0b4226846b5a7bcc7c033a35962b986200dfa7703d55e"}
SHARED = set()
PROTOCOL = "255d554c464c2888d8272a8ac6703175553db61a39ef0daf060e466c520e8be5"
BINDINGS = {
    "checkpoint": "F2 weights",
    "target_hash": "Targets in evaluation order, little-endian uint32",
    "selection": "Frozen external reader choice",
    "archive": "Prior aggregate on these documents",
}
ALTERNATIVE = "context_alternative"
COPY = "calibrated"
CONTROLS = ("native", "edit", "complete", "shared", "cache", ALTERNATIVE, COPY)
N = 64 * 256


def load():
    raw = (BASE / TRIAL).read_bytes()
    need(sha256(raw).hexdigest() == SOURCES[TRIAL] == report.PIN)
    return {TRIAL: json.loads(raw)}


def close(x, y):
    need(isfinite(x) and isfinite(y) and isclose(x, y, abs_tol=2e-12, rel_tol=0))


def commitments(x):
    raw = (BASE / "context_trial/DESIGN.md").read_bytes()
    need(sha256(raw).hexdigest() == x["protocol"] == PROTOCOL)
    table = {}
    for line in raw.decode().splitlines():
        if line.startswith("| "):
            key, value = line.split("|")[1:3]
            table[key.strip()] = value.strip().strip("`")
    for key, label in BINDINGS.items():
        need(x[key] == table[label])


def family(rows, controls, *, loss):
    """Check Holm within one outcome and one control set, before display rounding."""
    need(set(rows) == set(controls))
    adjusted = 0.
    for rank, k in enumerate(sorted(rows, key=lambda k: rows[k]["p"])):
        e = rows[k]
        p = e["p"]
        numerator = round(p * 100001)
        need(1 <= numerator <= 100001)
        close(p, numerator / 100001)
        adjusted = min(1., max(adjusted, (len(controls) - rank) * p))
        close(e["holm"], adjusted)
        lo, hi = e["ci95"]
        need(isfinite(lo) and isfinite(hi) and lo <= hi)
        counts = [e[key] for key in ("wins", "losses", "ties")]
        need(all(type(c) is int and c >= 0 for c in counts) and sum(counts) == 64)
        need(len(e["domains"]) == 4)
        close(e["mean"], fsum(e["domains"]) / 4)
        if loss:
            need(e["passes"] is (e["mean"] >= .01 and lo > 0 and adjusted < .05))


def reproduction(r):
    """The seventh control changes multiplicity but cannot change the six paired samples."""
    old = r["reproduction"]
    for k in ("documents", "positions", "choice", "domain_counts"):
        need(old[k] == r[k])
    for k in ("nll", "accuracy", "change"):
        need(old[k] == {label: v for label, v in r[k].items() if label != COPY})
    for metric in ("comparison", "accuracy_differences"):
        loss = metric == "comparison"
        family(old[metric], CONTROLS[:-1], loss=loss)
        family(r[metric], CONTROLS, loss=loss)
        for k in CONTROLS[:-1]:
            before, after = old[metric][k], r[metric][k]
            for field in ("mean", "domains", "p", "ci95", "wins", "ties", "losses"):
                need(before[field] == after[field])


def validate(data):
    need(set(data) == {TRIAL} and CONTROLS == report.CONTROLS)
    x = data[TRIAL]
    commitments(x)
    # The original verifier checks each domain, the paired changes, orientation,
    # document counts, probability adjustments and the offline clock summaries.
    r = report.check(x)
    reproduction(r)
    need(set(r["accuracy_points"]) == set(CONTROLS))
    need(set(r["domain_changes"]) == set(report.DOMAINS))
    for k in CONTROLS:
        a = r["accuracy_differences"][k]
        c = r["change"][k]
        need(all(type(c[t]) is int for t in ("added", "lost", "correct")))
        close(a["mean"] * N, c["added"] - c["lost"])
        for raw, pp in zip(a["domains"], r["accuracy_points"][k]["domains"], strict=True):
            close(100 * raw, pp)
    gains = r["comparison"]
    need({k for k in CONTROLS if not gains[k]["passes"]} == {ALTERNATIVE})
    need(gains[COPY]["wins"] == 64 and min(gains[COPY]["domains"]) > 0)
    need(gains[ALTERNATIVE]["mean"] < .01 and min(gains[ALTERNATIVE]["domains"]) < 0)
    for e in (gains[ALTERNATIVE], r["accuracy_differences"][ALTERNATIVE]):
        need(e["ci95"][0] < 0 < e["ci95"][1] and e["holm"] >= .05)
    need(r["accuracy_points"][COPY]["ci95"][0] > 0)
    need(set(x["lookup"]) == {COPY, "lookup4"})
    c = r["change"][COPY]
    need(0 <= x["lookup"][COPY]["ambiguous"] < c["added"] - c["lost"])
    need(x["methods_checked"] == 25 and "external_all_25_cpu" in x["offline"])
    return r


def interval(row, digits):
    lo, hi = row["ci95"]
    return rf"\([{lo:+.{digits}f},{hi:+.{digits}f}]\)"


def rows(r):
    lines = []
    for k in CONTROLS:
        loss = r["nll"][k]
        gain = loss - r["nll"]["contextual"]
        e, c = r["comparison"][k], r["change"][k]
        close(gain, e["mean"])
        lines.append(" & ".join([
            report.LABEL[k], f"{loss:.6f}", rf"\({gain:+.6f}\)", interval(e, 6),
            f"{e['holm']:.6f}", rf"{100*r['accuracy'][k]:.3f}\%",
            f"{c['added']:,} / {c['lost']:,}",
        ]) + r" \\")
    return "\n".join(lines)


def render(data):
    r = validate(data)
    x, c = data[TRIAL], r["change"][ALTERNATIVE]
    points = r["accuracy_points"]
    fields = dict(ROWS=rows(r), LOSS=f"{r['nll']['contextual']:.6f}",
                  TOP=rf"{100*r['accuracy']['contextual']:.3f}\%",
                  TOTAL=f"{r['positions']:,}", WINS=str(r["comparison"][COPY]["wins"]),
                  COPY_ACC=f"{points[COPY]['mean']:+.4f}", COPY_CI=interval(points[COPY], 4),
                  NET=str(c["added"] - c["lost"]), ALT_ACC=f"{points[ALTERNATIVE]['mean']:+.4f}",
                  ALT_CI=interval(points[ALTERNATIVE], 4), METHODS=str(x["methods_checked"]),
                  SECONDS=f"{x['offline']['external_all_25_cpu']['median_seconds']:.4f}",
                  AMBIGUOUS=str(x["lookup"][COPY]["ambiguous"]),
                  MIB=str(16384 * 640 * 2 // (1 << 20)))
    text = TEMPLATE.read_text()
    for name, value in fields.items():
        marker = f"@@{name}@@"
        need(text.count(marker) == 1)
        text = text.replace(marker, value)
    need("@@" not in text)
    return text


def verify():
    need(TEX.read_bytes() == render(load()).encode())


if __name__ == "__main__":
    print(render(load()), end="")
