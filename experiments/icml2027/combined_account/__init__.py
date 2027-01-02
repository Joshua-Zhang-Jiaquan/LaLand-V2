"""Replay two generated D2 invoices against the seven previously paid diagnostics."""

from hashlib import sha256 as checksum
from pathlib import Path

from combined_device import entry
import diagnostic_account as bills
from diagnostic_account import pin, require
import graph_account
import graph_effect
import reuse_account
import stable_account

ROOT = Path(__file__).resolve().parents[1]
COMPONENTS = "42d2c7c7ea3a93cd9b9755015dae403d59701eaf686085292399d6518b26d1b9"
SUMMARY = "b1d3390e93e672ec6629bf2f434827abd190cd91c8ab819f42d95142b7aaa0e6"
# SHA-256 of the two compact canonical worker specifications, without trailing LF.
SPECS = (
    "1eb8acbda053175318a90c1d523734cb77514a5ab7ae5f87457ea1faca639157",
    "bcf91eba9ec0aaf29bdf2c95fbe8c164b050a750eee319accba186a78d9e6a90",
)


def _terms():
    bills.read(ROOT / "combined_device/DESIGN.md", entry.DESIGN)
    require(bills.STUDIES == (("numerical", 30), ("throughput", 120)), "changed invoice terms")
    for i, (_, minutes) in enumerate(bills.STUDIES):
        spec = entry.spec(bool(i))
        require(checksum(entry.canonical(spec)).hexdigest() == SPECS[i]
                and spec["minutes"] == minutes and spec["phase"] == "diagnose"
                and spec["world"] == bills.WIDTH == 8 and spec["priority"] == 4
                and spec["credit_hours"] == 0 and spec["audit_targets"] is (i == 0),
                "changed combined diagnostic")


def opening():
    """Reconcile paid balances, the published study decision and receipt identities."""
    _terms()
    path = ROOT / "reuse_account/charges.json"
    old = reuse_account.paid_base(path, sha256=COMPONENTS,
                                  summary=ROOT / "reuse_summary/result.json", summary_sha256=SUMMARY)
    prior, = stable_account._load(path, COMPONENTS)["entries"]
    matches = graph_effect.read(ROOT / "graph_device/matches.json", reuse_account.MATCHES)
    require(entry.SUMMARY == SUMMARY and matches["reports"]["graph"] == entry.PRIOR_STRICT
            and prior["closed_sha256"] == entry.UNIT["closure"] and prior["billed_ms"] == 140000
            and old["diagnostic_chain_ms"] == 54_448_000 and old["open_qr7_cards"] == 32
            and old["decision"] == dict(teacher="captured", decoder="refresh",
                                       integration_candidate=True), "different paid prerequisites")
    used = set(old["used_sha256"])
    # The component ledger recorded a public result hash. Its distinct receipt
    # and other committed report identities must also be unavailable for reuse.
    for key in ("ticket", "report", "receipt"):
        h = entry.UNIT[key]
        require(pin(h) and h not in used, "repeated component identifier")
        used.add(h)
    used.update(matches["reports"].values())
    used.update(h for _, h in reuse_account.INVOICES)
    used.update((COMPONENTS, reuse_account.ARITHMETIC, reuse_account.TIMING, reuse_account.MATCHES))
    old["used_sha256"] = sorted(used)
    return old


def _bounded(path):
    p = Path(path)
    require(p.is_file() and not p.is_symlink() and 0 < p.stat().st_size <= 256*1024,
            "expected a small public JSON file")
    return p


def _timing_schema(export):
    """The slowest rank per update can carry either row type in either slot."""
    template = graph_effect.envelope(ROOT / "graph_device/timing.json", reuse_account.TIMING)
    slow = template["summary"]["warmup_sections"]["slowest"]["rows"]
    observed = export["summary"]["warmup_sections"]["slowest"]["rows"]
    for name, slot in slow.items():
        current = observed[name]
        for kind in ("linked", "ordinary"):
            n = current[kind]["observations"]
            require(type(n) is int and 0 <= n <= 8, "invalid slowest-rank coverage")
            slot[kind] = slot["all"] if n else dict(observations=0)
        require(current["all"]["observations"] == 8
                == current["linked"]["observations"] + current["ordinary"]["observations"],
                "incomplete timing rows")
    require(sum(x["linked"]["observations"] for x in observed.values()) <= 8,
            "same slowest rank cannot have two linked rows per step")
    stable_account._schema(export, template)
    for name in ("synchronized", "wall"):
        clock = export["summary"]["rates"][name]
        require(all(type(t) is float for t in (*clock["ci95"], *clock["block_seconds"])),
                "wrong interval or clock type")


def _envelope(path, digest, i, bill, used):
    envelope = graph_effect.envelope(_bounded(path), digest)
    h = envelope["receipt"]
    require(h not in used, "missing or reused result receipt")
    used.add(h)
    s = envelope["summary"]
    if i == 0:
        graph_effect.arithmetic(s)
    else:
        try:
            _timing_schema(envelope)
            graph_effect.timing(s)
        except (KeyError, TypeError, IndexError, ArithmeticError) as error:
            raise ValueError("malformed timing envelope") from error
    # Worker observations are lower bounds only. Never substitute them for billing.
    require(max(s["max_worker_seconds"], s.get("launcher_seconds", 0)) * 1000
            <= bill["billed_ms"] + 1e-6, "result clock exceeds billed duration")
    return s


def _settle(path, sha256, arithmetic, arithmetic_sha256, timing, timing_sha256):
    require((arithmetic is None) == (arithmetic_sha256 is None)
            and (timing is None) == (timing_sha256 is None), "need each result and its SHA-256")
    path = _bounded(path)
    old = opening()
    reference = graph_effect.envelope(ROOT / "graph_device/arithmetic.json",
                                      reuse_account.ARITHMETIC)
    used = set(old["used_sha256"])

    def predecessor():
        # Adapt the paid component balance to the original two-invoice verifier.
        paid = dict(stage_sha256=old["stage_sha256"], qr7_cards=old["open_qr7_cards"])
        for name in stable_account.POOLS:
            p = old["campaign"] if name == "campaign" else old["phases"]["diagnose"]
            paid[name] = dict(p, paid=p["original_paid"])
        return paid, old["cutoff_ms"], reference, used

    # Retain chronological, capacity, exact comparison, public history and booking checks.
    replay = entry.bind(graph_account.account, _opening=predecessor,
                        UNIT=COMPONENTS, COMPONENTS=SUMMARY)
    report = replay(path, sha256=sha256,
                    arithmetic=_bounded(arithmetic) if arithmetic is not None else None,
                    arithmetic_sha256=arithmetic_sha256)
    rows = report["entries"]
    charges = stable_account._load(path, sha256)["entries"]
    used.update(row["closed_sha256"] for row in charges)
    require(timing is None or len(rows) == 2, "timing requires a second bill")
    for h in (sha256, arithmetic_sha256, timing_sha256):
        if h is not None:
            require(pin(h) and h not in used, "repeated file identity")
            used.add(h)
    if arithmetic is not None:
        _envelope(arithmetic, arithmetic_sha256, 0, rows[0], used)
    observed = None
    if timing is not None:
        s = _envelope(timing, timing_sha256, 1, rows[1], used)
        observed = {k: s[k] for k in ("launcher_seconds", "max_worker_seconds", "cap_passed",
                                      "matches_arithmetic", "usable_for_feasibility")}

    paired = (rows[0]["success_in_limit"] and report["passed_checks"] == report["exact_checks"] == 5
              and report["prior_observations_match"] is True)
    require(len(rows) == 1 or paired, "missing public arithmetic prerequisite")
    charge = sum(r["billed_ms"] * bills.WIDTH for r in rows)
    require(charge == report["charge_ms"] and report["credit_ms"] == 0, "wrong diagnostic cost")
    for name, prior in (("diagnose", old["phases"]["diagnose"]), ("campaign", old["campaign"])):
        pool = report[name]
        require(pool["paid"] == prior["original_paid"] + charge
                and pool["room"] == prior["room"] - charge
                and pool["qr7_hold"] == prior["qr7_hold"], "duplicate cost or changed transfer hold")
    report.update(
        prior_charge_ms=old["diagnostic_chain_ms"],
        diagnostic_chain_ms=old["diagnostic_chain_ms"] + charge,
        priority=4, public_arithmetic_ok=paired, timing_sha256=timing_sha256, timing=observed,
        prior_arithmetic_sha256=reuse_account.ARITHMETIC, design_sha256=entry.DESIGN,
    )
    return report, charges[-1]["end_ms"], used


def account(path, *, sha256, arithmetic=None, arithmetic_sha256=None, timing=None, timing_sha256=None):
    """Return a public projection for either the first closure or the cumulative pair."""
    return _settle(path, sha256, arithmetic, arithmetic_sha256, timing, timing_sha256)[0]


def paid_base(path, *, sha256, arithmetic, arithmetic_sha256, timing, timing_sha256):
    """Rebuild the two successful paid balances for later review. No rate or launch authority."""
    result, cutoff, used = _settle(path, sha256, arithmetic, arithmetic_sha256, timing, timing_sha256)
    require(result["timing"] is not None and result["timing"]["usable_for_feasibility"]
            and all(r["success_in_limit"] for r in result["entries"]),
            "complete successful pair required")
    return reuse_account._base(result, cutoff, used, result["diagnostic_chain_ms"])
