"""Aggregate paired stream diagnostics without releasing prompts or document IDs."""

import json, math, sys
from pathlib import Path
from statistics import mean


def check(ok):
    if not ok:
        raise ValueError("unmatched or invalid diagnostic")


def report(root, arm):
    summary = {}
    for cap in [1024, 4096] if arm in ("C", "D") else [1024]:
        rows = [json.loads((root / f"{arm}-{rank}-{cap}.json").read_text()) for rank in range(8)]
        check(len({r["manifest"] for r in rows}) == 1)
        for rank, r in enumerate(rows):
            check(
                (r["arm"], r["capacity"], r["lang"], r["rep"], r["inserted"])
                == (arm, cap, ("english", "chinese")[rank // 4], (rank // 2) % 2, rank % 2)
            )
            check(r["length"] == 524288 and r["prompt_tokens"] == 524281)
            check(r["cache_pages"] == (cap if arm in ("C", "D") else 0))
            check(
                r["peak_reserved_gib"] <= 70
                and math.isfinite(r["prefix_positions_s"])
                and r["prefix_positions_s"] > 0
            )
        modes = ["normal", "correct", "wrong", "archive_off"] if cap == 4096 else ["normal"]
        info = summary[str(cap)] = dict(
            streams=4,
            peak_reserved_gib=max(x["peak_reserved_gib"] for x in rows),
            mean_prefix_positions_s=mean(x["prefix_positions_s"] for x in rows),
            by_language={},
        )
        for index, lang in enumerate(("english", "chinese")):
            by_lang = info["by_language"][lang] = {}
            for mode in modes:
                groups = {"far": [], "near": []}
                for removed in (4 * index, 4 * index + 2):
                    a, b = [rows[i]["answers"][mode] for i in (removed + 1, removed)]
                    check(len(a) == len(b) == 10)
                    for j, (x, y) in enumerate(zip(a, b, strict=True)):
                        check(x["depth"] == y["depth"] == j and x["gap"] == y["gap"])
                        for z in (x, y):
                            check(math.isfinite(z["first_nll"]) and z["first_nll"] >= 0)
                            check(z["exact"] <= z["first"] <= 1)
                            if "hit" in z:
                                check(z["hit"] <= z["eligible"])
                            if mode in ("correct", "wrong"):
                                check(z["hit"] == int(mode == "correct"))
                        groups["far" if x["gap"] > 262144 else "near"].append((x, y))
                for label, group in groups.items():
                    check(len(group) == 10)
                    result = dict(
                        n=len(group),
                        min_gap=min(x["gap"] for x, _ in group),
                        first=sum(x["first"] for x, _ in group),
                        exact=sum(x["exact"] for x, _ in group),
                        removed_exact=sum(y["exact"] for _, y in group),
                        first_nll=mean(x["first_nll"] for x, _ in group),
                        removed_minus_present_nll=mean(
                            y["first_nll"] - x["first_nll"] for x, y in group
                        ),
                    )
                    if arm in ("C", "D") and mode == "normal":
                        result.update(
                            hits=sum(x["hit"] for x, _ in group),
                            eligible=sum(x["eligible"] for x, _ in group),
                        )
                    by_lang.setdefault(label, {})[mode] = result
    return summary


if __name__ == "__main__":
    root = Path(sys.argv[1])
    results = {a: report(root, a) for a in ("A", "C", "B", "D")}
    (root / "distance-summary.json").write_text(json.dumps(results, indent=2, allow_nan=False))
