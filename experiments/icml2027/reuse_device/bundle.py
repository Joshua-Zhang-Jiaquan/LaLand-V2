"""Verify all generated timings before reducing a single worker. No tensor imports."""
from hashlib import sha256
from math import fsum, isfinite

from encoder_unit.validate import DATA, TEACHER, validate as encoder
from generated_device.bundle import _blob
from graph_device import bundle as prior_run
from refresh_unit.validate import validate as refresh
from reuse_summary import aggregate
from unit_device import bundle as original
from . import entry
from .entry import bind, canonical, require, spec

PREVIOUS = "559de73465ecfb3fdd054fa63b9e326336a169eeb79c82fea4323c4a5449ebe1"


def threshold(s):
    require(s["usable_for_feasibility"] is True and s["matches_arithmetic"] is True
            and s["approved"] is False and s["synthetic"] is True
            and s["credit_hours"] == 0, "failed reference")
    hi = s["rates"]["synchronized"]["ci95"][1]
    require(type(hi) in (float, int) and isfinite(hi) and 0 < hi < entry.THRESHOLD,
            "no registered shortfall")


def basis(folder, review, meta):
    entry.check_review(review)
    old, ticket = _blob(folder/"manifest.json")
    evidence, p = _blob(folder/"review.json")
    report, h = _blob(folder/"report.json")
    prior = review["prior"]
    require(ticket == prior["ticket"] and p == old["review"] and h == prior["report"]
            and review["closed"] == evidence["closed"]
            and (old["commit"], old["release"]) == entry.PREVIOUS
            and meta["release"] == review["release"] != old["release"]
            and entry.pin(meta["commit"]) and meta["commit"] != old["commit"],
            "changed launch, registered inputs or invoice chain")
    require(report["initial"]["teacher"] == TEACHER and report["updates"][0]["data"] == DATA,
            "different frozen teacher or first generated batch")
    arithmetic = prior_run.previous(folder, entry.graph.RID)
    s, receipt = prior_run.replay_timing(folder, arithmetic, ticket, prior["receipt"])
    threshold(s)
    raw = canonical(dict(summary=s, receipt=receipt)) + b"\n"
    require(receipt == prior["receipt"] and sha256(raw).hexdigest() == PREVIOUS,
            "changed integrated clock")
    return report


def validate_result(row, branch, capacity):
    require(type(row) is dict and row.get("mode") == "cuda_graph"
            and type(row.get("rank")) is int and 0 <= row["rank"] < 8
            and spec()["branches"][row["rank"]] == branch, "wrong hardware result")
    if branch == "encoder":
        encoder(row, row["rank"])
        require(row["capacity"] == capacity, "teacher memory identity mismatch")
    else:
        require(branch == "refresh", "wrong comparison")
        refresh(row, row["rank"])
        spans = [row["verification_memory"], *row["setup"].values()]
        spans.extend(p[k] for p in row["paired"] for k in ("graph", "refresh"))
        require(all(1000*s["peak_reserved_bytes"] <= 947*capacity for s in spans),
                "decoder exceeded allocator cap")


def worker(path):
    """Reconcile non-overlapping wall measurements with their outer rank interval."""
    row, h = original._blob(path)
    try:
        r = row["result"]
        require(type(r["rank"]) is int and row["rank"] == r["rank"], "rank mismatch")
        values = list(r["setup"].values())
        if row["branch"] == "encoder":
            values.extend(obs for w in r["windows"] for obs in w["paths"].values())
        else:
            values.extend(w[k] for w in r["paired"] for k in ("graph", "refresh"))
        span_ms = (row["end_ns"] - row["start_ns"]) / 1e6
        # Wall stamps use realtime. Individual durations use a monotonic clock.
        require(fsum(x["wall_ms"] for x in values) <= span_ms * 1.001 + 1,
                "component time exceeds rank lifetime")
    except (KeyError, TypeError, OverflowError, AttributeError) as e:
        raise ValueError("invalid rank envelope") from e
    return row, h


hardware = original.hardware
gather = bind(original.gather, spec=spec, validate_result=validate_result,
              aggregate=aggregate, _blob=worker)
replay = bind(original.replay, entry=entry, spec=spec, basis=basis, gather=gather)
