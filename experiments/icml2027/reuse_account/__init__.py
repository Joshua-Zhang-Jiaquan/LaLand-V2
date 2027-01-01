"""Offline cost of one generated component attempt. All costs are H100-milliseconds."""

import json
from pathlib import Path

import diagnostic_account as bills
from diagnostic_account import pin, require
import graph_account
import graph_effect
from graph_effect import project
from reuse_device import bundle, entry
import reuse_summary
import stable_account as stable

ROOT = Path(__file__).resolve().parents[1]
STAGE = "854900121854c3fde39c515218acce759c636e9cd27934110de70784b537cbb8"
INVOICES = (
    ("diagnostic_account/arithmetic.json",
     "2ebe2c793160a747d872962e424d7bbf8bb74dc95392e63575456076c31c72c4"),
    ("stable_account/charges.json",
     "c1fa865281281b87c343fb2a0ff1690a5a615c58d1121065da7de76efdc296da"),
    ("unit_account/charges.json",
     "e19fb43f8c49b741d1502fe7fb25a85834ac9d729dc48b471fec2ab04622715d"),
    ("graph_account/charges.json",
     "4255f1e0ee2e73577d09d4ab8660aeca9c51ca6efef52375aaa2aaa2785fad7b"),
)
ARITHMETIC = "c56ca750775ef5ae5c8126a42e1da1ab3687c8fb242978efd131ef74edc32e7b"
TIMING = "559de73465ecfb3fdd054fa63b9e326336a169eeb79c82fea4323c4a5449ebe1"
MATCHES = "21f46e8a33b4473222de8f15eae74d515792c01d8f57fc86449b88dd38f6152d"
LIMIT = 20 * 60_000
HOLD = LIMIT * bills.WIDTH
CHARGED = (397000, 541000, 3290000, 72000, 458000, 1908000)


def _terms():
    spec = entry.spec()
    require(
        all(type(spec[key]) is int for key in ("world", "priority", "minutes", "credit_hours",
                                               "width", "segment", "windows", "seed", "ceiling"))
        and spec["world"] == bills.WIDTH == 8 and spec["priority"] == 4
        and spec["kind"] == "generated" and spec["arm"] == "D2" and spec["seed"] == 42
        and (spec["width"], spec["segment"], spec["windows"]) == (131072, 4096, 4)
        and spec["minutes"] * 60_000 == LIMIT and HOLD * 3 == 8 * bills.HOUR
        and spec["phase"] == "diagnose" and spec["training"] is spec["approved"] is False
        and spec["credit_hours"] == 0 and spec["branches"] == ["encoder", "refresh"] * 4
        and spec["protocol"] == reuse_summary.DESIGN and spec["ceiling"] == 169454,
        "changed component terms",
    )


def _base(paid, cutoff, used, chain):
    """Adapt the exact closing balances to diagnostic_account's opening schema."""
    def pool(name):
        p = paid[name]
        require(p["paid"] + p["qr7_hold"] + p["room"] == p["limit"], "ledger imbalance")
        return dict(original_paid=p["paid"], qr7_hold=p["qr7_hold"], room=p["room"],
                    limit=p["limit"])

    return dict(
        stage_sha256=paid["stage_sha256"], input_sha256=paid["input_sha256"],
        cutoff_ms=cutoff, used_sha256=sorted(used), open_qr7_cards=paid["qr7_cards"],
        phases={"diagnose": pool("diagnose")}, campaign=pool("campaign"),
        diagnostic_chain_ms=chain, credit_ms=0,
    )


def opening():
    """Replay the six pinned public bills, including the first unsuccessful comparison."""
    _terms()
    invoices = [stable._load(ROOT / path, digest) for path, digest in INVOICES]
    rows = [r for data in invoices for r in data["entries"]]
    paid = graph_account.account(
        ROOT / INVOICES[-1][0], sha256=INVOICES[-1][1],
        arithmetic=ROOT / "graph_device/arithmetic.json", arithmetic_sha256=ARITHMETIC,
    )
    require(
        all(d["stage_sha256"] == STAGE for d in invoices)
        and tuple(r["billed_ms"] for r in rows) == CHARGED
        and all(r["status"] == "job_succeeded" for r in rows)
        and all(a["end_ms"] <= b["created_ms"] for a, b in zip(rows, rows[1:]))
        and rows[-1]["closed_sha256"] == entry.PRIOR["closure"]
        and all(r["success_in_limit"] for r in paid["entries"])
        and paid["passed_checks"] == paid["exact_checks"] == 5
        and paid["prior_observations_match"] is True and paid["credit_ms"] == 0,
        "incomplete prior chain",
    )

    base = graph_effect.reference(True)
    arithmetic = graph_effect.envelope(ROOT / "graph_device/arithmetic.json", ARITHMETIC)
    timing = graph_effect.envelope(ROOT / "graph_device/timing.json", TIMING)
    proof = graph_effect.read(ROOT / "graph_device/matches.json", MATCHES)
    graph_effect.arithmetic(arithmetic["summary"])
    graph_effect.timing(timing["summary"])
    project.verify(proof, base["arithmetic"]["summary"], arithmetic["summary"],
                   base["timing"]["summary"], timing["summary"])
    bundle.threshold(timing["summary"])
    t = proof["timing"]
    require(
        timing["receipt"] == entry.PRIOR["receipt"] and TIMING == bundle.PREVIOUS
        and proof["reports"]["graph_timing"] == entry.PRIOR["report"]
        and proof["starts"] and all(proof["updates"].values())
        and t["setup"] and t["metrics"] == t["inputs"] == 120 and all(t["states"].values()),
        "different integrated timing prerequisite",
    )
    receipts = [
        stable._load(stable.FAILURE, stable.FAILURE_SHA)["receipt"],
        base["arithmetic"]["receipt"], base["timing"]["receipt"],
        entry.graph.UNIT["receipt"], arithmetic["receipt"], timing["receipt"],
    ]
    used = set(receipts) | {r["closed_sha256"] for r in rows}
    require(len(used) == 12 and all(map(pin, used)), "reused prior identity")
    chain = bills.WIDTH * sum(CHARGED)
    reader = bills._opening(STAGE)
    for name, pool in (("diagnose", reader["phases"]["diagnose"]), ("campaign", reader["campaign"])):
        require(paid[name]["paid"] == pool["original_paid"] + chain
                and paid[name]["room"] == pool["room"] - chain
                and paid[name]["qr7_hold"] == pool["qr7_hold"], "repeated charge or transfer hold")
    require(paid["qr7_cards"] == 32 and paid["campaign"]["qr7_hold"] == 5510400000,
            "unexpected temporary reserve")
    return dict(_base(paid, rows[-1]["end_ms"], used, chain),
                synchronized_upper=timing["summary"]["rates"]["synchronized"]["ci95"][1])


def _summary(path, digest):
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 256 * 1024,
            "invalid aggregate length or file")
    raw = bills.read(path, digest)
    data = json.loads(raw, object_pairs_hook=bills.unique)
    require(reuse_summary.canonical(data) + b"\n" == raw, "expected canonical public summary")
    return reuse_summary.verify(data)["decision"]


def _settle(path, sha256, summary, summary_sha256):
    require((summary is None) == (summary_sha256 is None), "supply both summary and digest")
    old = opening()
    current = stable._load(path, sha256)
    require(type(current) is dict and current.keys() == {"stage_sha256", "entries"}
            and type(current["entries"]) is list and len(current["entries"]) == 1,
            "expected exactly one terminal entry")
    row, = current["entries"]
    require(type(row) is dict and row.keys() == bills.FIELDS and pin(row["closed_sha256"])
            and row["closed_sha256"] not in old["used_sha256"],
            "missing or repeated closure")

    def start(stage):
        require(stage == old["stage_sha256"], "different reader evidence")
        return old

    replay = entry.bind(bills.account, _opening=start, STUDIES=(("reuse", LIMIT // 60_000),))
    report = replay(path, sha256=sha256)
    event, = report["entries"]
    prior = (old["phases"]["diagnose"], old["campaign"])
    room = min(p["room"] for p in prior)
    event.update(booked_ms=HOLD, room_at_booking_ms=room - HOLD,
                 room_after_ms=room - report["charge_ms"])
    for name, before in zip(stable.POOLS, prior, strict=True):
        after = report[name]
        require(
            after["paid"] == before["original_paid"] + report["charge_ms"]
            and after["room"] == before["room"] - report["charge_ms"]
            and after["paid"] + after["qr7_hold"] + after["room"] == after["limit"],
            "invoice mismatch",
        )
    choice = None
    if summary is not None:
        require(summary_sha256 not in (*old["used_sha256"], row["closed_sha256"]),
                "reused summary commitment")
        candidate = _summary(summary, summary_sha256)
        if event["success_in_limit"]:
            choice = candidate
    report.update(
        priority=4, prior_charge_ms=old["diagnostic_chain_ms"],
        diagnostic_chain_ms=old["diagnostic_chain_ms"] + report["charge_ms"],
        prior_input_sha256=old["input_sha256"], arithmetic_sha256=ARITHMETIC,
        timing_sha256=TIMING, matches_sha256=MATCHES,
        synchronized_upper=old["synchronized_upper"], threshold=entry.THRESHOLD,
        summary_sha256=summary_sha256, decision=choice,
    )
    return report, row, old


def account(path, *, sha256, summary=None, summary_sha256=None):
    """One terminal charge. A missing summary or failed bill cannot supply a decision."""
    return _settle(path, sha256, summary, summary_sha256)[0]


def paid_base(path, *, sha256, summary, summary_sha256):
    """Recheck all seven paid bills for a possible later offline account. No authority."""
    report, row, old = _settle(path, sha256, summary, summary_sha256)
    require(report["decision"] is not None, "need verified result and successful in-limit closure")
    used = old["used_sha256"] + [row["closed_sha256"], summary_sha256]
    return dict(_base(report, row["end_ms"], used, report["diagnostic_chain_ms"]),
                decision=report["decision"], summary_sha256=summary_sha256)
