"""Render only verified anonymous aggregates."""

from . import DECODER, VOCAB


def _ms(row, arm, field):
    return row[arm][field] / row["calls_per_path"] / 1e6


def _ratio(r):
    return f"{r:.5f}"


def _gib(n):
    return f"{n / 2**30:.3f}"


def markdown(result):
    decoder, vocab = result["decoder"], result["vocabulary"]
    studies = (("Decoder", DECODER, decoder), ("Vocabulary", VOCAB, vocab))
    lines = [
        "# Generated D2 unit timings on eight H100s",
        "",
        "Four cards compared eager decoder checkpointing with graph replay. Four other "
        "cards compared native vocabulary loss with reusable FP32 scratch. Each "
        "comparison uses 4,096 positions and preserves its own arithmetic checks.",
        "",
        "A green signal requires lower overall candidate wall time on every card and "
        "lower pooled time in each run order. Ties fail that condition. The ratio "
        "divides total baseline time by total candidate time. Values above one favor "
        "the candidate.",
        "",
        "| Study | Green signal | Faster cards | Wall ratio | Card ratios, min / median / max |",
        "|---|---|---:|---:|---:|",
    ]
    for title, _, study in studies:
        ratios = " / ".join(map(_ratio, study["wall_ratio_range"]))
        signal = "Yes" if study["green"] else "No"
        overall = _ratio(study["all"]["ratios"]["wall_ns"])
        lines.append(f"| {title} | {signal} | {study['faster_cards']}/4 | {overall} | {ratios} |")
    lines += [
        "",
        "## Synchronized wall time",
        "",
        "Times are milliseconds per call. Each decoder pair compares two four-call "
        "windows. Each vocabulary pair compares two individual segments. Wins, ties "
        "and losses count paired windows or segments from the candidate’s perspective.",
        "",
        "| Study | First path | Pairs | Calls per path | Baseline ms | Candidate ms | Ratio "
        "| Wins / ties / losses |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for title, (a, b), study in studies:
        for name, row in [("Both orders", study["all"]), (a, study["orders"][a]),
                          (b, study["orders"][b])]:
            lines.append(
                f"| {title} | {name} | {row['pairs']} | {row['calls_per_path']} "
                f"| {_ms(row, a, 'wall_ns'):.5f} | {_ms(row, b, 'wall_ns'):.5f} "
                f"| {_ratio(row['ratios']['wall_ns'])} "
                f"| {row['faster']} / {row['tied']} / {row['slower']} |"
            )
    lines += [
        "",
        "## CUDA events",
        "",
        "Stream spans are milliseconds per call. The decoder reports the entire "
        "unit. Vocabulary backward includes segment replay.",
        "",
        "| Span | Baseline ms | Candidate ms | Ratio |",
        "|---|---:|---:|---:|",
    ]
    for label, key, study, (a, b) in (
        ("Decoder", "event_ns", decoder, DECODER),
        ("Vocabulary forward", "forward_ns", vocab, VOCAB),
        ("Vocabulary backward", "backward_ns", vocab, VOCAB),
    ):
        row = study["all"]
        lines.append(f"| {label} | {_ms(row, a, key):.5f} | {_ms(row, b, key):.5f} "
                     f"| {_ratio(row['ratios'][key])} |")
    lines += [
        "",
        "## Memory and setup",
        "",
        "Each value is the largest reported allocator peak across four devices. "
        "Peaks can occur on different cards. Decoder graph pools remain present "
        "in both timed paths. Vocabulary memory covers both paths and all checks.",
        "",
        "| Phase | Allocated GiB | Reserved GiB |",
        "|---|---:|---:|",
    ]
    for name, key in (("Eager before graph", "before_graph"), ("Graph setup", "capture"),
                      ("Eager timed", "eager"), ("Graph timed", "graph"),
                      ("Decoder verification", "verification")):
        row = decoder["memory"][key]
        lines.append(f"| {name} | {_gib(row['allocated'])} | {_gib(row['reserved'])} |")
    v = vocab["memory"]
    setup = decoder["memory"]["total_capture_ns"] / 4e6
    lines += [
        f"| Vocabulary run | {_gib(v['allocated'])} | {_gib(v['reserved'])} |",
        "",
        f"Decoder capture averaged {setup:.3f} ms per card outside timing. The maximum "
        f"vocabulary board estimate was {_gib(v['board'])} GiB. End readings can miss "
        "external peaks. The decoder has no equivalent board estimate.",
        "",
        "These generated component timings omit complete training updates and "
        "distributed gradient synchronization. They give no end-to-end rate, "
        "training credit or deployment approval.",
    ]
    return "\n".join(lines) + "\n"
