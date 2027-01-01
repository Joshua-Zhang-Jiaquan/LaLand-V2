"""Replay the pinned F2 archive without model or array dependencies."""

import argparse
import base64
from hashlib import sha256
import json
from math import fsum, isclose, isfinite
from pathlib import Path
import re
from statistics import median
from struct import Struct

from remote_endpoint import require, table

PIN = "fafb4781809b22d609156bfe9491625212d00adaf46b5e02966bb81e24290335"
RECEIPT = "347ee3b726194b9d1620f0bd851e679a866d3cfcc5d593f07a83c512bff184f4"
FILES = ["bind.json", *(f"pair-{i:02d}.json" for i in range(20))]
FORMAT = Struct("<" + str(2 * 18 * 256) + "f")
GROUPS = ("en", "zh")
# Add the first tuple of columns and subtract the second. Each column has
# 256 target losses per direction. Columns 0, 4 and 11 are crop, intact and exchange.
TERMS = {
    "live_length": ((0,), (4,)),
    "live_identity": ((11,), (4,)),
    "exchange_minus_length": ((11,), (0,)),
    "off_length": ((1,), (5,)),
    "off_identity": ((12,), (5,)),
    "live_feedback_length": ((6, 0), (4, 2)),
    "live_feedback_identity": ((6, 11), (4, 13)),
    "linear": ((16, 10), (9, 17)),
}


def evidence(pin):
    require(pin == PIN, "expected the final F2 development pin")
    d = table.load(pin)
    require(
        d["receipt"] == RECEIPT and d["results"]["linear_interpretable"] is True,
        "archive or disabled control mismatch",
    )
    return d


def _decode(record, i):
    require(
        set(record) == {"index", "likelihood", "flags", "ordered"}
        and type(record["index"]) is int
        and record["index"] == i
        and re.fullmatch("[0-9a-f]{64}", record["ordered"]),
        "unexpected pair record",
    )
    flags = record["flags"]
    require(
        len(flags) == 2
        and all(
            len(r) == 7
            and all(len(f) == 8 and all(type(v) is bool for v in f) for f in r)
            and not any(r[6])
            for r in flags
        ),
        "invalid flags or changed disabled input",
    )
    raw = base64.b64decode(record["likelihood"], validate=True)
    require(len(raw) == FORMAT.size, "unexpected score count")
    scores = FORMAT.unpack(raw)
    require(all(isfinite(x) and x >= 0 for x in scores), "invalid target loss")

    def values(j):
        for offset in (0, 18 * 256):
            start = offset + 256 * j
            yield from scores[start : start + 256]

    require(
        all(a == b for a, b in zip(values(10), values(17), strict=True)),
        "disabled target losses differ",
    )
    # Sum signed terms once before division, preserving exact cancellations.
    return {
        key: fsum(
            sign * x for sign, cols in ((1, plus), (-1, minus)) for j in cols for x in values(j)
        )
        / 512
        for key, (plus, minus) in TERMS.items()
    }


def _archive(folder, d):
    require(
        folder.is_dir()
        and not folder.is_symlink()
        and {p.name for p in folder.glob("pair-*.json")} == set(FILES[1:]),
        "expected a complete private archive",
    )
    receipt, raw = sha256(), []
    for name in FILES:
        path = folder / name
        require(
            path.is_file() and not path.is_symlink() and path.stat().st_size <= 65536,
            "unexpected archive member",
        )
        data = path.read_bytes()
        receipt.update(f"{sha256(data).hexdigest()}  {name}\n".encode())
        raw.append(data)
    require(receipt.hexdigest() == d["receipt"], "archive receipt mismatch")
    require(json.loads(raw[0]) == d["binding"], "different measurement binding")
    records = [json.loads(buf) for buf in raw[1:]]
    pairs = [_decode(record, i) for i, record in enumerate(records)]
    ordered = json.dumps([r["ordered"] for r in records], separators=(",", ":")).encode()
    require(sha256(ordered).hexdigest() == d["ordered"], "changed ordered page commitments")
    return pairs


def _balanced(values, omit=None):
    total = []
    for start in (0, 10):
        keep = [values[i] for i in range(start, start + 10) if i != omit]
        total.append(fsum(keep) / len(keep))
    return fsum(total) / 2


def _stats(values):
    leave = [_balanced(values, i) for i in range(20)]
    return dict(
        mean=_balanced(values),
        positive=sum(x > 0 for x in values),
        tied=values.count(0),
        median=median(values),
        by_domain={lang: fsum(values[j : j + 10]) / 10 for lang, j in zip(GROUPS, (0, 10))},
        drop_one_range=[min(leave), max(leave)],
    )


def summarize(pairs):
    require(
        len(pairs) == 20
        and all(
            r.keys() == TERMS.keys() and all(type(v) is float and isfinite(v) for v in r.values())
            for r in pairs
        ),
        "incomplete pair effects",
    )
    effects = {key: _stats([r[key] for r in pairs]) for key in TERMS}
    joint = sum(r["live_length"] > 0 and r["live_identity"] > 0 for r in pairs)
    return dict(
        version="opening-influence-v1",
        post_hoc=True,
        split="development",
        arm="F2",
        step=11778,
        seed=42,
        source=PIN,
        receipt=RECEIPT,
        pairs=20,
        native_joint_positive=joint,
        both_negative_on_deletion=sum(
            all(_balanced([r[k] for r in pairs], i) < 0 for k in ("live_length", "live_identity"))
            for i in range(20)
        ),
        effects=effects,
    )


def verify(d, prior):
    """Cross-check released means. Order statistics require private replay."""
    expected = dict(
        version="opening-influence-v1",
        post_hoc=True,
        split="development",
        arm="F2",
        step=11778,
        seed=42,
        source=PIN,
        receipt=RECEIPT,
        pairs=20,
    )
    require(
        {k: v for k, v in d.items() if k not in ("native_joint_positive", "effects", "both_negative_on_deletion")} == expected
        and d["post_hoc"] is True
        and d["effects"].keys() == TERMS.keys(),
        "unexpected release",
    )
    source = prior["results"]["effects"]["all"]
    for key, row in d["effects"].items():
        require(
            set(row) == {"mean", "by_domain", "positive", "tied", "median", "drop_one_range"}
            and set(row["by_domain"]) == set(GROUPS),
            "unexpected release field",
        )
        p, t = row["positive"], row["tied"]
        lo, hi = row["drop_one_range"]
        m = row["median"]
        require(
            type(p) is type(t) is int
            and min(p, t) >= 0
            and p + t <= 20
            and all(
                type(v) is float and isfinite(v)
                for v in [lo, hi, m, row["mean"], *row["by_domain"].values()]
            )
            and lo <= hi
            and lo - 2e-12 <= row["mean"] <= hi + 2e-12
            and (p <= 10 or m > 0)
            and (p >= 10 or m <= 0)
            and (p + t >= 10 or m < 0)
            and (p + t <= 10 or m >= 0),
            "invalid sign counts, median or deletion range",
        )
        for group in ("all", *GROUPS):

            def take(r):
                return r["mean"] if group == "all" else r["by_domain"][group]

            ref = (
                take(source["live_identity"]) - take(source["live_length"])
                if key == "exchange_minus_length"
                else take(source[key])
            )
            require(
                isclose(take(row), ref, abs_tol=2e-12, rel_tol=0),
                f"mean discrepancy for {key} in {group}",
            )
    a, b = (d["effects"][k]["positive"] for k in ("live_length", "live_identity"))
    n = d["both_negative_on_deletion"]
    bounds = [d["effects"][k]["drop_one_range"] for k in ("live_length", "live_identity")]
    require(type(n) is int and 0 <= n <= 20
            and (n == 0 or all(lo < 0 for lo, _ in bounds))
            and (n != 20 or all(hi < 0 for _, hi in bounds))
            and (n == 20 or any(hi >= 0 for _, hi in bounds)),
            "invalid joint deletion count")
    both = d["native_joint_positive"]
    require(
        type(both) is int and max(0, a + b - 20) <= both <= min(a, b),
        "impossible joint positive count",
    )
    return d


def run(private, pin):
    prior = evidence(pin)
    return verify(summarize(_archive(private, prior)), prior)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--private", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.private, args.sha256), sort_keys=True, allow_nan=False, indent=2))
