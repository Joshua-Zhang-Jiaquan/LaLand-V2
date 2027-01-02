"""Verify the frozen public MAIN-COMPETITION release, without private inputs.

From experiments/icml2027 run python -B -m competition.check_result on one
numerical thread. The four file hashes are external to the results. The
checks below independently derive contrasts and simultaneous limits from
published levels, SDs and critical values. Draws, SDs, pointwise quantiles,
model bytes and private replay records cannot be regenerated here.
"""

from hashlib import sha256
import json
from math import cos, fsum, isfinite, pi, sqrt
from pathlib import Path

import numpy as np


PINS = {
    "registration.json": "6c571772a49e0e2ee357844fd632ee4cfd6cf757997a20d14447b5b8fc34cd85",
    "training-validation.json": "201e6d8fa16d22222fdcad045cd6bd15c505c8a115839ad435e4703aa79deda6",
    "result.json": "a469e1fb88d7792c8bd5deda458199fdfbeea069b9248c8a9a1ea9c25dbd5106",
    "TABLES.md": "d5a9f269b04566f737294abd68a123f11716d059d3fc009fdf01dc9abdc77271",
}
_HERE = Path(__file__).resolve().parent
_FILES = ("competition/DESIGN.md", "competition/__init__.py", "competition/training.py",
          "competition_report/__init__.py")
_MODES = ("once", "fixed", "update")
_ARMS = "SRXOFUAB"
_DOMAINS = ("English", "Chinese", "math", "QA")
_CONTRASTS = "SO SF SU OF OU FU AU BU RU XU".split()
_VOTES = ("wins", "ties", "losses")


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _keys(d, keys):
    _check(type(d) is dict and d.keys() == set(keys), "unexpected fields")


def _int(n, low, high):
    _check(type(n) is int and low <= n <= high, "invalid count")
    return n


def _real(x):
    _check(type(x) is float and isfinite(x), "invalid real value")
    return x


def _pins(*values):
    for v in values:
        _check(type(v) is str and len(v) == 64 and set(v) <= set("0123456789abcdef"),
               "invalid digest")


def _recipe():
    # Draw the three matrices in sequence. Use a separate seed-42 generator
    # for the schedule. No training code or stored model parameters needed.
    gen = np.random.Generator(np.random.PCG64(42))
    parts = [gen.standard_normal(d * 16) / sqrt(d) for d in (40, 16, 16)]
    initial = np.concatenate([*parts, np.zeros(16)]).astype("<f8")
    _check(initial.size == 1168, "parameter count")
    gen = np.random.Generator(np.random.PCG64(42))
    order = np.asarray([gen.permutation(192) for _ in range(32)], dtype="<i4")
    return sha256(initial).hexdigest(), sha256(order).hexdigest()


def _rate(step):
    if step <= 48:
        return .01 * step / 48
    return .001 + .0045 * (1 + cos(pi * (step - 48) / 1488))


def _fit(reg):
    src = reg["source"]
    _keys(reg["modes"], _MODES)
    _keys(reg["heads"], _MODES)
    _pins(*reg["heads"].values(), reg["records"], src["base"], src["theta"],
          src["features"], src["projection"], src["upstream"], src["driver"])
    _check(len(set(reg["heads"].values())) == 3 and reg["replayed"] == [1489, 1536]
           and src["documents"] == 192 and src["targets"] == 192 * 256
           and src["candidates"] == 1631569, "fit dimensions or replay")
    _check((src["initial"], src["order"]) == _recipe(), "initialization or order changed")
    stats = {}
    for mode in _MODES:
        epochs = reg["modes"][mode]
        _check(type(epochs) is list and len(epochs) == 32, "incomplete fit")
        for i, r in enumerate(epochs, 1):
            _check((r["epoch"], r["step"], r["targets"], r["updates"], r["candidates"])
                   == (i, 48*i, src["targets"], 48, src["candidates"]), "fit schedule")
            _check(abs(_real(r["rate_first"]) - _rate(48*i - 47)) < 1e-17
                   and abs(_real(r["rate_last"]) - _rate(48*i)) < 1e-17, "learning rates")
            _check(_real(r["loss"]) > 0
                   and 0 < _real(r["mean_gradient_norm"]) <= _real(r["max_gradient_norm"]) <= 1
                   and _int(r["clipped"], 0, 48) == 0, "fit loss or clipping")
            for clock in ("cpu_ns", "wall_ns"):
                _check(type(r[clock]) is int and r[clock] > 0, "missing fit clock")
        stats[mode] = {k: sum(row[k] for row in epochs)
                       for k in ("updates", "targets", "cpu_ns", "wall_ns")}
        stats[mode]["final_epoch_nll"] = epochs[-1]["loss"]
    return stats


def _lineage(reg, val, result):
    s, v, e = reg["source"], val["binding"], result["binding"]
    prior = e["prior"]
    _check(s["commit"] == "4249d68aa901e61e86cb3ba4e5372fbcadbaabebd54a18d6da71fd7f9937318b"
           and s["design"] == "ddbb0c95a2448491c1ddb22dd32475a6b18103d8e4c7fa25b60637ba54d57ca0",
           "wrong fit or design commit")
    expected = {f: sha256((_HERE.parent / f).read_bytes()).hexdigest() for f in _FILES}
    _check(s["sources"] == v["dependencies"] == e["sources"] == expected, "source lineage")
    _check(v["fit"] == PINS["registration.json"] and v["records"] == reg["records"]
           and e["train_validation"] == PINS["training-validation.json"]
           and (v["order"], e["order"]) == ("192:240", "0:64")
           and v["driver"] == e["driver"], "fit and validation linkage")
    _check(reg["heads"] == v["parameters"] == e["model"]
           and s["projection"] == v["transform"] == prior["transform"]
           and s["base"] == v["prior"] == prior["fit"], "frozen inputs changed")
    _check((prior["step"], prior["seed"]) == (11778, 42)
           and e["input"] == "2f883b147d1621e26228bcfa4ef9fa87aa2616af3d4434560227b7d772b1cd43"
           and result["linked_targets"] == prior["targets"] ==
           "b3f2dfcceaaa136553b8755f9e5b7d0d74e98ad469f3908dede69779f44db772",
           "wrong panel or targets")
    _pins(v["driver"], v["source"], val["records"], result["records"], result["reducer"],
          result["panel_digest"], *(x for k, x in prior.items() if k not in ("seed", "step")))


def _work(work, documents):
    # Counts here are release observations. Their underlying per-query
    # supports and mutation trials are absent from the public aggregate.
    keys = ("candidates", "postings", "max_width", "mutations", "comparisons", "refresh_changed")
    counts = {48: (416080, 388081, 57, 54, 32298, 1015),
              64: (516668, 629502, 58, 70, 42300, 1184)}
    _keys(work, (*keys, "mass", "prefix", "vs_stable", "clips"))
    _check(tuple(work[k] for k in keys) == counts[documents], "changed work counters")
    c, p, w, _, _, changes = counts[documents]
    n = 256 * documents
    _check(15 <= w <= 79 and 15*n + w-15 <= c <= min(w*n, 15*n+p)
           and p <= 64*n and changes <= n, "invalid support")
    _keys(work["clips"], "SOFUAB")
    _check(all(_int(x, 0, n) == 0 for x in work["clips"].values())
           and all(0 <= _real(work[k]) <= 1e-12 for k in ("mass", "prefix", "vs_stable")),
           "clipping, normalization or prefix check failed")


def _level(row, targets):
    _check(_real(row["nll"]) > 0, "nonpositive NLL")
    return _int(row["hits"], 0, targets)


def _levels(val, readers):
    _check((val["documents"], val["targets"]) == (48, 12288), "wrong validation panel")
    _keys(val["levels"], "SOFUAB")
    for row in val["levels"].values():
        _level(row, 12288)
    _keys(readers, _ARMS)
    for r in readers.values():
        domains = r["domains"]
        _keys(domains, _DOMAINS)
        for d, n in [(r, 64), *((row, 16) for row in domains.values())]:
            _check(d["documents"] == n and d["targets"] == n*256
                   and _level(d, n*256) == _real(d["hit_rate"]) * n*256, "invalid reader level")
        _check(sum(d["hits"] for d in domains.values()) == r["hits"]
               and abs(fsum(d["nll"] for d in domains.values())/4 - r["nll"]) < 1e-14,
               "domain levels do not reconcile")
    _check([readers[k]["hits"] for k in "SRX"] == [7586, 7568, 8252], "baseline drift")


def _effect(row, before, after, hit):
    _keys(row["domains"], _DOMAINS)
    _keys(row["by_domain"], _DOMAINS)
    residual = 0.
    for d in (None, *_DOMAINS):
        a, b = (r if d is None else r["domains"][d] for r in (before, after))
        votes = row if d is None else row["by_domain"][d]
        delta = _real(row["mean"] if d is None else row["domains"][d])
        n = a["documents"]
        wins, ties, losses = (_int(votes[k], 0, n) for k in _VOTES)
        _check(wins + ties + losses == n and (delta <= 0 or wins) and (delta >= 0 or losses),
               "infeasible document votes")
        if hit:
            support = votes["transitions"]
            gain = _int(support["gains"], wins, min(a["targets"] - a["hits"], b["hits"]))
            lost = _int(support["losses"], losses, min(a["hits"], b["targets"] - b["hits"]))
            change = b["hits"] - a["hits"]
            _check(gain - lost == change == delta * a["targets"]
                   and wins - 256*losses <= change <= 256*wins - losses,
                   "incorrect hit displacement")
        else:
            residual = max(residual, abs(a["nll"] - b["nll"] - delta))
            _check(residual <= 1e-14, "incorrect loss displacement")
    parts = row["by_domain"].values()
    _check(all(sum(p[k] for p in parts) == row[k] for k in _VOTES), "domain vote totals")
    if hit:
        _check(all(sum(p["transitions"][k] for p in parts) == row["transitions"][k]
                   for k in ("gains", "losses")), "domain transition totals")
    return residual


def _family(metric, comparison, replay):
    family = comparison[metric]
    readers, effects = comparison["readers"], family["effects"]
    _check((family["documents"], family["targets"], family["seed"], family["draws"])
           == (64, 16384, 177313, 20000) and len(effects) == len(_CONTRASTS), "wrong family")
    critical = _real(family["critical"])
    independent = _real(replay["critical"])
    _check(critical > 0 and replay["effects"] == 10 and replay["constant"] == 0
           and abs(independent-critical) <= 1e-12 and 0 <= _real(replay["maximum"]) <= 1e-12,
           "independent interval check failed")
    largest = 0.
    for (left, right), row in zip(_CONTRASTS, effects, strict=True):
        _check((row["left"], row["right"], row["label"]) == (left, right, f"{left}->{right}"),
               "contrast identity or ordering")
        delta = _effect(row, readers[left], readers[right], metric == "hit")
        largest = max(largest, delta)
        sd = _real(row["sd"])
        _check(sd > 0 and row["descriptive"] is False, "unexpected constant effect")
        radius = critical * sd
        lo, hi = row["mean"] - radius, row["mean"] + radius
        _check(row["simultaneous"] == [lo, hi], "SD and simultaneous limits disagree")
        _check(abs((row["mean"] - independent*sd) - lo) <= 1e-12
               and abs((row["mean"] + independent*sd) - hi) <= 1e-12,
               "independent critical value changes bounds")
        # This nesting is an observation specific to the pinned release.
        bounds = row["pointwise"]
        _check(type(bounds) is list and len(bounds) == 2 and
               lo <= _real(bounds[0]) <= row["mean"] <= _real(bounds[1]) <= hi,
               "unexpected pointwise limits")
    return largest


def _material(loss, hit):
    return (not loss["descriptive"] and loss["mean"] >= .01
            and loss["simultaneous"][0] > 0
            and (hit["descriptive"] or hit["simultaneous"][1] >= 0))


def _decisions(comparison):
    losses = comparison["loss"]["effects"]
    hits = comparison["hit"]["effects"]
    passed = {x["label"]: _material(x, y) for x, y in zip(losses, hits, strict=True)}
    flags = dict(refresh_priority=all(passed[f"{k}->U"] for k in "SOFAB"),
                 one_step_fallback=passed["S->O"], fixed_pool_over_S=passed["S->F"],
                 refresh_over_R=passed["R->U"])
    for key, expected in (("material", passed), ("decisions", flags)):
        _keys(comparison[key], expected)
        _check(all(comparison[key][k] is v for k, v in expected.items()), "wrong decision")
    return "U" if flags["refresh_priority"] else "O" if flags["one_step_fallback"] else "S"


def _gain(comparison):
    levels = comparison["readers"]
    s, o, u = (levels[k]["nll"] for k in "SOU")
    _check(s > o > u, "wrong ordering of losses")
    fraction = (s-o)/(s-u)
    so, _, su = comparison["loss"]["effects"][:3]
    _check(abs(so["mean"]/su["mean"] - fraction) <= 1e-13
           and round(fraction*100, 3) == 94.044, "wrong share of S to U gain")
    return dict(one_step_nats=s-o, refresh_nats=s-u, refresh_over_one_step_nats=o-u,
                one_step_share_percent=fraction*100)


def _checks(reg, val, result, tables):
    stats = _fit(reg)
    _lineage(reg, val, result)
    _work(val["work"], 48)
    _work(result["work"], 64)
    panel = result["comparison"]
    _check(panel["protocol"] == "MAIN-COMPETITION", "unexpected protocol")
    _levels(val, panel["readers"])
    independent = result["independent"]
    worst = max(_family(k, panel, independent[k]) for k in ("loss", "hit"))
    critical_errors = {k: abs(independent[k]["critical"] - panel[k]["critical"])
                       for k in ("loss", "hit")}
    choice, gain = _decisions(panel), _gain(panel)
    body = {k: v for k, v in panel.items() if k != "sha256"}
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    _check(sha256(encoded).hexdigest() == panel["sha256"], "comparison digest")
    # Use the producer only for the final byte-for-byte Markdown comparison.
    from competition_report import render
    _check(render(panel).encode() == tables, "changed published table")
    return dict(parameters_per_fit=1168, epochs_per_fit=32, fit_targets_per_epoch=49152,
                training=stats, training_validation=val["levels"], training_validation_targets=12288,
                development_targets=16384, contrast_slices=100, simultaneous_intervals=20,
                maximum_level_error=worst, critical_differences=critical_errors,
                material=panel["material"], decisions=panel["decisions"],
                recommended=choice, **gain)


def _decode(files):
    _keys(files, PINS)
    for name, expected in PINS.items():
        _check(sha256(files[name]).hexdigest() == expected, f"wrong public file digest for {name}")
    return (json.loads(files["registration.json"]), json.loads(files["training-validation.json"]),
            json.loads(files["result.json"]), files["TABLES.md"])


def verify():
    """Verify the four pinned byte streams and declared public sources before returning totals."""
    return _checks(*_decode({name: (_HERE / name).read_bytes() for name in PINS}))


if __name__ == "__main__":
    print(json.dumps(verify(), sort_keys=True, indent=2, allow_nan=False))
