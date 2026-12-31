"""Pin two development aggregates and verify their paired lexical cache effects."""

import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = (
    HERE.parent / "suffix_transfer/paired-8834.json",
    HERE.parent / "suffix_cache/f2-8954.json",
)
PINS = (
    "9b4f8c8b530a7cfef2fa0519fd7244d8b7410209cb87566df7e9e87b068bc4a8",
    "7346963889fe0a8d0ad5365a429c096b9cff7decc3ff9f521743f9d998974edc",
)
DOMAINS = ("english", "chinese", "math", "qa")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def source(path, pin):
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == pin, "Unexpected source digest")
    return json.loads(raw)


def inputs():
    return tuple(source(p, h) for p, h in zip(FILES, PINS, strict=True))


def close(x, y):
    check(math.isclose(x, y, abs_tol=1e-12, rel_tol=0), "Paired arithmetic mismatch")


def records(a, b):
    for d in (a, b):
        check(
            (d["split"], d["draws"], d["seed"]) == ("development", 10000, 42), "Sampling mismatch"
        )
    check(
        (a["step"], a["documents"], a["targets"], tuple(a["domains"]))
        == (8834, 236, 60416, DOMAINS),
        "Unexpected four-domain sample",
    )
    check(
        (b["step"], b["arm"], b["pairs"], b["targets"], b["prior"])
        == (8954, "F2", 20, 10240, "neural_16384.posterior_length"),
        "Unexpected packed sample",
    )
    for name in ("engine.py", "index.py", "oracle.py"):
        check(a["source"][name] == b["implementation"][name], "Different cache implementations")
    check(
        a["decision"]["common"] is True and a["decision"]["reader_gap"] is False,
        "Changed transfer result",
    )
    pack = b["comparisons"]["neural_16384"]
    check(pack["primary"] is False and pack["beyond"] is False, "Changed extension result")
    hit = a["coverage"]["16384"]["all"]
    check(
        (hit["targets"], hit["active"], hit["correct"]) == (60416, 18219, 12921),
        "Hit counts changed",
    )
    rows = []

    def add(panel, arm, rule, metric, key, left, right):
        first = panel == "A"
        data = a if first else b
        study = a["readers"][arm] if first else pack["scores"]
        d = study[key]
        domains = DOMAINS if first else DOMAINS[:2]
        lo, hi = d["ci95"]
        check(math.isfinite(lo) and lo < d["mean"] < hi and math.isfinite(hi), "Invalid interval")
        categories = ("positive", "negative", "ties" if first else "tied")
        counts = [d[name] for name in categories]
        check(
            all(type(n) is int and n >= 0 for n in counts)
            and sum(counts) == (236 if first else 20),
            "Incorrect paired count",
        )
        check(set(d["by_domain"]) == set(domains), "Wrong domains")
        close(d["mean"], sum(d["by_domain"].values()) / len(domains))
        for domain in (None, *domains):

            def value(name):
                r = study[name]
                return r["mean"] if domain is None else r["by_domain"][domain]

            close(value(key), value(left) - value(right))
            if key == "gain":
                close(value(key), value("gain_correct") + value("gain_elsewhere"))
            if key == "posterior_length":
                close(value(key), value("length_older_correct") + value("length_elsewhere"))
        clear = metric == "base" or (first and metric == "width")
        check(lo > 0 if clear else lo < 0 < hi, "Figure caption conflicts with interval")
        rows.append(
            dict(
                panel=panel,
                arm=arm,
                step=data["step"],
                rule=rule,
                comparison=metric,
                source_key=key,
                reference=left,
                alternative=right,
                neural_tokens=16384,
                cache_tokens=16384 if first else 65536,
                mean_nats_per_target=d["mean"],
                ci95_low=lo,
                ci95_high=hi,
                units="document" if first else "reciprocal pair",
                paired_units=sum(counts),
                targets=data["targets"],
                draws=data["draws"],
                seed=data["seed"],
                source_sha256=PINS[0 if first else 1],
            )
        )

    for metric, key, left in (
        ("base", "gain", "cue"),
        ("width", "extra", "posterior_4"),
        ("fixed", "last_vs_fixed", "fixed_16"),
    ):
        for arm in ("F2", "F1"):
            add("A", arm, "posterior", metric, key, left, "posterior_16")
    for metric, suffix in (("base", "gain"), ("width", "length")):
        for rule in ("posterior", "fixed"):
            left = "base" if metric == "base" else rule + "_16"
            add("B", "F2", rule, metric, rule + "_" + suffix, left, rule + "_65")
    return rows
