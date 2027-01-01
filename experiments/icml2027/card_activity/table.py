"""Render only completed aligned comparisons with independently recorded file pins."""

from hashlib import sha256
from pathlib import Path

from .report import verify, check, ROLES, w, width_checks

BASE = Path(__file__).resolve().parent


def read_all():
    pins = width_checks._parse((BASE / "pins.json").read_bytes())
    files = {p.stem: p for p in (BASE / "evidence").glob("*.json")}
    check(set(files) == set(pins) and 1 <= len(files) <= 12, "unexpected inventory")
    records = {}
    for name, path in files.items():
        blob = path.read_bytes()
        check(
            not path.is_symlink() and sha256(blob).hexdigest() == pins[name],
            "changed aggregate",
        )
        row = verify(width_checks._parse(blob))
        a, t = row["arm"], row["width"]
        check(
            a in ROLES and t in w.WIDER and name == f"{a}-{t}", "mismatched stage"
        )
        records[t, a] = row
    return records


def render(records):
    yield "# Variation in GPU activity across aligned eight-card readings\n"
    yield (
        "Share of busy variation refers to squared deviations in percentage points. "
        "The power shares use squared deviations in watts. All-low is the weighted share of polls "
        "where all eight cards read below 50% busy. Each sampled update has equal weight. "
        "The two ranges compare card means over the profile and card readings within a poll, respectively.\n"
    )
    yield "| Reader | Width | Polls | Busy | Range of means (pp) | Mean range (pp) | Persistent card | Common time | Residual | All-low |"
    yield "|---|" + "---:|" * 9

    def shares(d):
        return [
            "n/a" if d["share"][k] is None else f"{d['share'][k]:.3%}"
            for k in ("persistent_card", "common_time", "residual")
        ]

    for (width, a), row in sorted(records.items()):
        b = row["busy_pct"]
        yield "| " + " | ".join(
            [
                f"[{a}](evidence/{a}-{width}.json)",
                f"{width:,}",
                f"{row['accepted_polls']:,}",
                f"{b['mean']:.2f}%",
                f"{b['card_mean_range']:.2f}",
                f"{row['mean_within_poll_range_pp']:.2f}",
                *shares(b),
                f"{row['all_cards_below_50_fraction']:.2%}",
            ]
        ) + " |"
    yield "\n## Board power\n"
    yield "| Reader | Width | Mean (W) | Range of means (W) | Persistent card | Common time | Residual | Mean skew (ms) |"
    yield "|---|" + "---:|" * 7
    for (width, a), row in sorted(records.items()):
        p = row["power_w"]
        yield "| " + " | ".join(
            [
                a,
                f"{width:,}",
                f"{p['mean']:.1f}",
                f"{p['card_mean_range']:.1f}",
                *shares(p),
                f"{row['mean_skew_ms']:.2f}",
            ]
        ) + " |"
    yield (
        "\n[Method and limits](README.md) · [Source comparisons](../width_activity/TABLES.md). "
        "Indices identify cards within a profile. Polls are asynchronous and can capture different parts of a kernel or collective. "
        "These descriptive variances cannot separate compute, communication and input delays. "
        "A quiet card could finish early or receive less work. A busy card could be waiting in a collective."
    )


if __name__ == "__main__":
    print("\n".join(render(read_all())))
