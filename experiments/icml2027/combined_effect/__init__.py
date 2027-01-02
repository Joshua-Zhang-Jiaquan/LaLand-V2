"""Public reference envelopes and derived D2 throughput and warmup differences."""
from pathlib import Path

from diagnostic_summary import SECTIONS, near
from graph_effect import arithmetic, envelope, timing
from stable_device.entry import require

ROOT = Path(__file__).resolve().parents[1] / "graph_device"
BASE = {
    "arithmetic": "c56ca750775ef5ae5c8126a42e1da1ab3687c8fb242978efd131ef74edc32e7b",
    "timing": "559de73465ecfb3fdd054fa63b9e326336a169eeb79c82fea4323c4a5449ebe1",
}


def reference(timed):
    return {k: envelope(ROOT / (k + ".json"), v) for k, v in BASE.items()
            if timed or k == "arithmetic"}


def validate(a, t=None):
    """Check both rate intervals, section means, shares and signed clock margins."""
    arithmetic(a)
    if t is None:
        return
    timing(t)
    for group in ("all", "slowest"):
        v = t["warmup_sections"][group]
        near(v["margin_seconds"], v["rank_seconds"] - v["event_seconds"])
        for name, phase in v["phases"].items():
            require(type(phase["mean_ms"]) is float and phase["mean_ms"] >= 0
                    and (phase["mean_ms"] > 0 or name in ("clip", "optimizer", "input_setup")),
                    "invalid section mean")
            seconds = phase["mean_ms"] * v["observations"] / 1000
            near(seconds, phase["share"] * v["event_seconds"])
            near(seconds, phase["rank_share"] * v["rank_seconds"])


def effect(graph, combined):
    """Both inputs are validated timing summaries for equivalent generated trajectories."""
    rates, savings = {}, {}
    for clock in ("synchronized", "wall"):
        x, y = (s["rates"][clock] for s in (graph, combined))
        a, b = x["positions_per_second"], y["positions_per_second"]
        rates[clock] = dict(graph=a, combined=b, delta=b-a, ratio=b/a,
                            saved_seconds_per_update=(x["seconds"]-y["seconds"]) / 100)
    for group in ("all", "slowest"):
        a, b = (s["warmup_sections"][group] for s in (graph, combined))
        savings[group] = {k: a["phases"][k]["mean_ms"] - b["phases"][k]["mean_ms"]
                          for k in SECTIONS}
    return dict(positions_per_second=rates, warmup_saved_ms=savings)
