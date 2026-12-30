"""Rebuild the small public table from independently approved private receipts."""

from evaluate import DOMAINS
from evaluation.long_context import digest
from .campaign import FINALISTS, require, scored


def summary(packet, expected, operation, automatic):
    scored(packet, operation, expected)
    outcome = packet["outcome"]
    require(
        outcome["evidence"] == packet["bridge_sha256"]
        and digest(outcome["selection"]) == outcome["selection_sha256"],
        "changed comparison",
    )
    models = {}
    for name in sorted(FINALISTS):
        original = automatic[name]["intervals"][-1]["development"]
        require(digest(original) == packet["terminal"][name]["original"], "changed automatic score")
        rows = outcome["packet"]["results"][name]
        stats = {}
        for basis in ("gpu_hours", "positions"):
            row = rows[basis]
            require(
                row["split"] == "development" and row["oracle"] is False, "unexpected inference"
            )
            stats[basis] = {
                key: row[key]
                for key in ("step", "positions", "hours", "seconds_per_token", "nll", "net")
            }
        linked = original["linked"]["overall"]
        stats["terminal"] = dict(
            short_minus_full_nll=original["metrics"]["short_minus_full_nll"],
            linked_exact=round(linked["queries"] * linked["learned"]["exact"]),
            linked_queries=linked["queries"],
            by_language={
                d: {k: original["domains"][d][k] for k in ("net", "region_hit", "exact", "removed")}
                for d in DOMAINS[:2]
            },
            replay_max_abs_nll=packet["terminal"][name]["max_abs_nll"],
        )
        models[name] = stats
    return dict(
        version="finalists-development-v1",
        seed=42,
        split="development",
        width=16384,
        scoring_h100_hours=packet["allocation"]["scheduler_h100_hours"],
        models=models,
        score_plan=operation["spec"]["finalist_plan"],
        evidence=packet["evidence_sha256"],
    )
