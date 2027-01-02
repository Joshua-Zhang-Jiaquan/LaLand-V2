"""Pinned public clocks and allocations. No caller-supplied speed estimates."""

from fractions import Fraction as F
from hashlib import sha256
import gc
import json
from pathlib import Path

import combined_account
from combined_effect import BASE, project, reference
import diagnostic_account as bills
from diagnostic_account import pin, require
from graph_effect import envelope, read
from reuse_account import ARITHMETIC, STAGE, TIMING
import stage_account as stages

ROOT = Path(__file__).resolve().parents[1]
BOUNDARIES = "cb5b8dfc1a707d78d4b18cebc40404b72c80fbe198952e6659b5ed82a4bbd1fc"
STOPS = (11002, 11394, 11514, 11650)
FILES = ("charges", "arithmetic", "matches", "timing")


def boundaries(folder):
    """Commit every boundary in the lineage, including receipts outside the study."""
    expected = sorted(f"{a}-{n}.json" for a in stages.ARMS for n in (8954, *stages.STOPS))
    require(
        not folder.is_symlink() and sorted(p.name for p in folder.glob("*.json")) == expected,
        "changed boundary roster",
    )
    digest = sha256()
    data = {}
    for name in expected:
        path = folder / name
        require(path.is_file() and not path.is_symlink(), "redirected boundary")
        raw = path.read_bytes()
        digest.update(f"{sha256(raw).hexdigest()}  {name}\n".encode())
        data[name] = raw
    require(digest.hexdigest() == BOUNDARIES, "changed boundary receipts")
    return {
        key: json.loads(raw, parse_float=F, object_pairs_hook=bills.unique)
        for key, raw in data.items()
    }


def residuals(records, receipts):
    """Return (billed seconds, optimizer seconds) for each stop and each reader."""
    require(
        tuple(stages.STOPS[1:5]) == STOPS and tuple(stages.ARMS) == ("F1", "F2", "H1", "H2"),
        "changed historical coverage",
    )
    rows = {}
    for i, stop in enumerate(STOPS, 1):
        clocks = []
        for arm in stages.ARMS:
            bill = records[arm][i]
            prior = receipts[f"{arm}-{stages.STOPS[i-1]}.json"]
            d = receipts[f"{arm}-{stop}.json"]
            x = d["interval"]
            ms, elapsed = bill["billed_ms"], x["seconds"]
            require(
                stages.PHASES[i] == "finalist" and bill["through"] == d["step"] == stop
                and d["arm"] == arm and d["previous"] == prior["step"]
                and bill["parent"] == d["previous_checkpoint"] == prior["checkpoint"]
                and d["reported_gate"] is (None if i % 2 else True)
                and d["width"] == (131072 if i <= 2 else 262144)
                and x["updates"] == stop - prior["step"]
                and x["positions"] == x["updates"] * d["width"] * 16
                and type(ms) is int and 0 < ms <= bill["minutes"] * 60000
                and type(elapsed) in (int, F) and 0 < elapsed <= F(ms, 1000),
                "unmatched interval or invalid charge",
            )
            clocks.append((F(ms, 1000), F(elapsed)))
        rows[stop] = tuple(clocks)
    return rows


def _files(options):
    require(options.keys() <= {x + s for x in FILES for s in ("", "_sha256")}, "unknown input")
    paths, pins = {}, {}
    for k in FILES:
        value, h = options.get(k), options.get(k + "_sha256")
        if value is None and h is None:
            continue
        require(value is not None and pin(h) and h not in pins.values(), "invalid file or SHA-256")
        p = Path(value)
        require(
            p.is_file() and not p.is_symlink() and 0 < p.stat().st_size <= 256 * 1024,
            "expected a small public evidence file",
        )
        paths[k], pins[k] = p, h
    require(
        len(paths) in (0, 1, 3, 4) and tuple(paths) == FILES[:len(paths)],
        "need charges, an optional arithmetic and agreement pair, then optional timing",
    )
    return paths, pins


def _rate(summary):
    require(summary["usable_for_feasibility"] is True, "unusable generated clock")
    return F(100 * 16 * 131072) / F(str(summary["rates"]["synchronized"]["seconds"]))


def diagnostic(**options):
    """Keep prior graph evidence even when a new valid bill has no matched timing."""
    paths, pins = _files(options)
    # Each independent timing check builds a recursive bootstrap histogram.
    # Release completed cycles before replaying the next block.
    gc.collect()
    require(BASE == dict(arithmetic=ARITHMETIC, timing=TIMING), "different graph reference")
    graph = reference(True)
    rates = {"Graph": _rate(graph["timing"]["summary"])}
    if not paths:
        old = combined_account.opening()
        gc.collect()
        return rates, pins, old["diagnostic_chain_ms"], "Seven prior diagnostics only."
    invoice = combined_account.account(
        paths["charges"], sha256=pins["charges"],
        arithmetic=paths.get("arithmetic"), arithmetic_sha256=pins.get("arithmetic"),
        timing=paths.get("timing"), timing_sha256=pins.get("timing"),
    )
    require(
        invoice["stage_sha256"] == STAGE and invoice["credit_ms"] == 0,
        "wrong accounting scope",
    )
    rows = invoice["entries"]
    charge = invoice["diagnostic_chain_ms"]
    gc.collect()
    if "matches" not in paths:
        return rates, pins, charge, "The new charge has no accompanying comparison."
    proof = read(paths["matches"], pins["matches"])
    a = envelope(paths["arithmetic"], pins["arithmetic"])
    t = envelope(paths["timing"], pins["timing"]) if "timing" in paths else None
    delta = project.verify(
        proof, graph["arithmetic"]["summary"], a["summary"],
        graph["timing"]["summary"] if t else None, t["summary"] if t else None,
    )
    gc.collect()
    if not invoice["public_arithmetic_ok"] or not project.matched(proof, a["summary"]):
        status = "Combined arithmetic or historical agreement failed."
    elif t is None:
        status = "Combined arithmetic matched. No verified timing supplied."
    elif delta is None or not all(r["success_in_limit"] for r in rows):
        status = "Combined timing, trajectory or allocation checks failed."
    else:
        rates["Combined"] = _rate(t["summary"])
        status = "Both combined closures and the matched timing passed the public checks."
    return rates, pins, charge, status


def inputs(**options):
    receipts = boundaries(ROOT / "boundary_snapshot/evidence")
    records = json.loads(bills.read(bills.STAGE, STAGE), object_pairs_hook=bills.unique)
    # Replays stage_account.calculate, boundary chain validation and QR7 holds.
    base = bills._opening(STAGE)
    rates, pins, charge, status = diagnostic(**options)
    rooms = {k: v["room"] for k, v in base["phases"].items()}
    rooms["diagnose"] -= charge
    rooms["campaign"] = base["campaign"]["room"] - charge
    rooms["qr7"] = base["campaign"]["qr7_hold"]
    require(
        min(rooms.values()) >= 0 and rooms["qr7"] == 5510400000
        and sum(rooms[k] for k in base["phases"]) == rooms["campaign"],
        "unbalanced campaign",
    )
    return dict(
        clocks=residuals(records, receipts), rates=rates, pins=pins, status=status,
        hours={k: F(ms, bills.HOUR) for k, ms in rooms.items()},
    )
