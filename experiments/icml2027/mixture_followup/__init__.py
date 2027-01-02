"""Verify two released development aggregates without reopening any document."""
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import mean

from mixture_transfer import audit, fixed
from mixture_transfer.audit import ARM, CHOSEN, close, require
from mixture_transfer.mix_choice import EARLY, controls

HERE = Path(__file__).resolve().parent
PINS = {
    "mix-rest.json": "778e631ee32183de325729a425d6ab68ed588c8b92fa0c202e0d9b754c16dcb6",
    "mix-fixed-rest.json": "8bcea095aee670a4a8ad1dad03164feb54f9b9d336acaecf5b60025d8ccf42dd",
    "reference.json": "a3e8b9a83fcc3b827e3554598dfcb3a128ec663dbc7ceddcaa54f1e3e0bf0924",
}
SOURCE = "67758c9d1c7faa6a436cd69db40f0bf8edab9ad0dd36aa832b9de196e3cec234"
SIGNATURE = "3f1b201b885126829c05c7f271cf8082ea6c605cb488c7e797c1c2f5c28928b2"
STATS = ("mean", "ci95", "p", "wins", "losses", "ties", "without_best", "domains")
COUNT, MORE = 64, 172


def records():
    def record(name):
        raw = (HERE / name).read_bytes()
        require(sha256(raw).hexdigest() == PINS[name], "different aggregate")
        return json.loads(raw)
    return tuple(record(name) for name in PINS)


def project(raw):
    """Project an authenticated earlier report to the seven relevant means."""
    require(sha256(raw).hexdigest() == SOURCE, "different 236-history reference")
    x = json.loads(raw)
    ref = {k: x[k] for k in ("model", "pin", "code", "choice", "documents",
                              "positions", "domain_counts")}
    return dict(ref, archive=SOURCE, nll={k: x["nll"][k] for k in EARLY})


def pooled(a, b):
    """Only combine means with equal numbers of targets per history."""
    return (COUNT * a + MORE * b) / (COUNT + MORE)


def _tests(data, pairs):
    tests, scores = data["comparisons"], data["means"]
    require(set(tests) == set(pairs) and len(tests) == 39, "missing comparison")
    p_holm = 0.
    for j, key in enumerate(sorted(tests, key=lambda k: tests[k]["p"])):
        a, b = pairs[key]
        x = tests[key]
        require(set(x) == {*STATS, "holm", "adjusted", "meets"} and key == a+" vs "+b
                and set(x["domains"]) == set("0123") and type(x["ci95"]) is list
                and len(x["ci95"]) == 2 and all(map(isfinite, x["ci95"]))
                and x["ci95"][0] <= x["ci95"][1] and 0. < x["p"] <= 1., "bad paired summary")
        close(scores[b] - scores[a], x["mean"])
        close(mean(x["domains"].values()), x["mean"])
        counts = [x[k] for k in ("wins", "ties", "losses")]
        best = MORE*x["mean"] - (MORE-1)*x["without_best"]
        require(all(type(v) is int and v >= 0 for v in counts) and sum(counts) == MORE
                and isfinite(best) and best >= max(x["domains"].values()) - 1.e-11,
                "inconsistent history counts or removal")
        close(x["p"] * 100001, round(x["p"] * 100001))
        p_holm = min(1., max(p_holm, (39-j)*x["p"]))
        close(p_holm, x["holm"])
        close(min(1., 2*p_holm), x["adjusted"])
        require(x["meets"] is (x["mean"] >= .01 and x["ci95"][0] > 0 and x["adjusted"] < .05),
                "wrong decision")
    missing = [b for key, (a, b) in pairs.items() if a == CHOSEN and not tests[key]["meets"]]
    require(missing == data["unresolved"] and len(missing) == 9, "unresolved set changed")
    # Reconstruct every secondary domain mean from the chosen policy's comparisons.
    def domain(arm, d):
        return 0. if arm == CHOSEN else tests[CHOSEN+" vs "+arm]["domains"][d]
    for key, (a, b) in pairs.items():
        for d in "0123":
            close(domain(b, d) - domain(a, d), tests[key]["domains"][d])


def validate(rest, follow, ref):
    choice, first, heads, prior = audit.records()
    _, means, _ = audit.reconcile(choice, first, heads, prior)
    earlier = fixed.entries()
    fixed.verify(*earlier)
    require(set(rest) == set(first) and rest["group"] == "rest"
            and rest["selection"] == first["selection"] == audit.PICK
            and rest["chosen"] == CHOSEN and rest["id"] == first["id"]
            and rest["signature"] == SIGNATURE and rest["reference"] == SOURCE
            and rest["histories"] == MORE and rest["targets"] == MORE*256, "wrong selection or split")
    require(set(ref) == {"archive", "model", "pin", "code", "choice", "documents", "positions",
                         "domain_counts", "nll"} and ref["archive"] == SOURCE
            and ref["model"] == "original-f2-011778" and ref["choice"] == "contextual"
            and ref["pin"] == prior["checkpoint"] and ref["code"] == prior["measurement"]
            and ref["documents"] == COUNT+MORE and ref["positions"] == 256*(COUNT+MORE)
            and ref["domain_counts"] == [59]*4 and set(ref["nll"]) == set(EARLY),
            "wrong reference group")
    names, pairs = controls(choice["policy"])
    scores = rest["means"]
    require(set(names) == set(scores) and len(scores) == 28
            and all(isfinite(v) and v >= 0. for v in scores.values()), "bad means")
    for k in EARLY:
        close(pooled(means[k], scores[k]), ref["nll"][k])
    audit.convex(scores, ARM)
    _tests(rest, pairs)
    require(set(follow) == set(earlier[0]) and follow["n"] == MORE
            and follow["inputs"] == PINS["mix-rest.json"] and follow["protocol"] == fixed.CHECK,
            "different fixed-weight experiment")
    fixed.validate_tests(follow["loss"], follow["means"], MORE)
    close(follow["means"][ARM], scores[CHOSEN])
    for k in fixed.REFERENCES:
        close(follow["means"][k], scores[k])
        old = rest["comparisons"][CHOSEN+" vs "+k]
        new = follow["loss"][ARM+" vs "+k]
        require(all(old[field] == new[field] for field in STATS), "different unadjusted evidence")
    return earlier[0], follow


def combined(primary, other):
    """Descriptive whole-panel losses and counts. No pooled intervals or p-values."""
    require((primary["n"], other["n"]) == (COUNT, MORE), "wrong denominators")
    all_means = {k: pooled(primary["means"][k], other["means"][k]) for k in fixed.FORECASTS}
    summary = dict(n=COUNT+MORE, means=all_means, effects={})
    for key, (a, b) in fixed.TESTS.items():
        x, y = primary["loss"][key], other["loss"][key]
        effects = {k: x[k]+y[k] for k in ("wins", "ties", "losses")}
        require(sum(effects.values()) == COUNT+MORE, "wrong paired counts")
        delta = all_means[b] - all_means[a]
        close(delta, pooled(x["mean"], y["mean"]))
        domains = {k: pooled(x["domains"][k], y["domains"][k]) for k in "0123"}
        close(mean(domains.values()), delta)
        summary["effects"][key] = dict(mean=delta, domains=domains, **effects)
    return summary
