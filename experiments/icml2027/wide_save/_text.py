"""Verify ordinary development scores independently of the training runtime."""

import math
from pathlib import Path

from boundary_snapshot import pin
from restart_audit import check, digest, read
from width_checks import _number

_DOMAINS = ("english", "chinese", "math", "qa")
_BASE = Path(__file__).resolve().parents[1] / "window_gain/evidence/windows-8954.json"
_BASE_SHA = "265930be031514f44965585f6d3216d227d5397de3d0b21a4828a59b27101d98"
_IDENTITY = dict(
    protocol="causal-prefix-v1",
    split="development",
    panel="214f5ce73b76a915f2a27026cdfb9a7b8d6ad7ffa026a03a56e34c53d0095dd2",
    tokenizer="5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    decoder="ar",
    region_metric="shortlist_induced_top4",
    world=8,
)
_TRIALS = (
    "candidate_hit",
    "shortlist_hit",
    "hit",
    "region_hit",
    "first",
    "exact",
    "removed",
    "latest",
    "stale",
    "unrelated",
)


def _panel(rows, span, size):
    domains = _DOMAINS if size == 64 else _DOMAINS[:2]
    expected = [(domain, i, span) for domain in domains for i in range(size)]
    check(
        type(rows) is list
        and digest([(r["domain"], r["id"], r["span"]) for r in rows]) == digest(expected)
        and all(pin(r["source"]) for r in rows),
        "wrong development order, source or document span",
    )


def _cases(rows, reference, span=16384):
    ordinary = span == 16384
    _panel(rows, span, 64 if ordinary else 20)
    check(
        all(
            pin(r["suffix"])
            and type(r["tokens"]) is int
            and r["tokens"] == 256
            and type(r["bytes"]) is int
            and r["bytes"] > 0
            for r in rows
        ),
        "invalid development targets",
    )
    fields = ("domain", "id", "suffix", "tokens", "bytes")
    check(
        digest([[r[k] for k in fields] for r in rows]) == reference["targets"],
        "wrong development suffixes",
    )
    if ordinary:
        fields = ("domain", "id", "span", "source", "suffix", "tokens", "bytes")
        check(
            digest([[r[k] for k in fields] for r in rows]) == reference["cases"],
            "changed ordinary panel",
        )


def _scores(rows, metrics):
    for length in ("short", "long"):
        values = metrics[length]
        for field in ("nll", "first", "accuracy", "first_accuracy", "background"):
            x = [r[length][field] for r in rows]
            check(
                all(_number(v) and v >= 0 for v in x)
                and (not field.endswith("accuracy") or max(x) <= 1)
                and _number(values[field])
                and math.isclose(
                    math.fsum(x) / len(rows), values[field], rel_tol=1e-12, abs_tol=1e-12
                ),
                "wrong ordinary mean",
            )
        nll = values["nll"]
        bpb = nll * len(rows) * 256 / (math.log(2) * sum(r["bytes"] for r in rows))
        check(
            _number(values["bits_per_byte"])
            and _number(values["perplexity"])
            and math.isclose(bpb, values["bits_per_byte"], rel_tol=1e-12)
            and math.isclose(math.exp(nll), values["perplexity"], rel_tol=1e-12),
            "wrong ordinary normalization",
        )
    gap = metrics["short"]["nll"] - metrics["long"]["nll"]
    check(
        _number(metrics["short_minus_full_nll"])
        and abs(gap - metrics["short_minus_full_nll"]) < 1e-12,
        "wrong context contrast",
    )


def text(report, anchor):
    """Check a mid-stage report and the same-width profile. Return None on success."""
    cap = report["span"]
    check(
        type(cap) is int
        and cap in (131072, 262144)
        and report["retrieve"] is False
        and report["constructed"] == report["trials"] == []
        and anchor["retrieve"] is True,
        "wrong ordinary or profile packet",
    )
    original = read(_BASE, _BASE_SHA)["results"]
    for packet in (report, anchor):
        expected = dict(_IDENTITY, span=cap)
        check(
            digest({k: packet[k] for k in expected}) == digest(expected)
            and packet.get("promotion") is None
            and packet.get("denoise") is None,
            "unexpected development identity or decision",
        )
        rows = packet["rows"]
        _cases(rows, original["ordinary"])
        check(set(packet["domains"]) == set(_DOMAINS), "wrong domains")
        for d in _DOMAINS:
            _scores([r for r in rows if r["domain"] == d], packet["domains"][d])
        _scores(rows, packet["metrics"])
        for key, field in (("causal", "nll"), ("first", "first")):
            check(
                _number(packet[key]) and packet[key] == packet["metrics"]["long"][field],
                "wrong development score",
            )
    _cases(anchor["constructed"], original["constructed"], cap)
    _panel(anchor["trials"], cap, 20)
    check(
        all(
            type(r["gap"]) is int
            and 0 < r["gap"] < cap
            and all(type(r[k]) is int and r[k] in (0, 1) for k in _TRIALS)
            for r in anchor["trials"]
        ),
        "wrong profile trial shape",
    )
