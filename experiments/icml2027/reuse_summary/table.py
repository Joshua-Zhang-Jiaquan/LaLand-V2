"""Render verified generated component evidence."""

NAME = {
    "native": "native teacher", "cast": "cast-only teacher", "staged": "staged eager teacher",
    "captured": "captured teacher", "graph": "graph decoder", "refresh": "refresh decoder",
}
STUDIES = ("teacher", "decoder")


def _comparisons(report):
    for section, label in (("comparisons", "Decision"), ("diagnostics", "Diagnostic")):
        for study in STUDIES:
            for _, c in sorted(report[study][section].items()):
                pair = c["candidate"] + " vs " + c["reference"]
                yield label, pair, c


def _counts(s):
    return f"{s['wins']} / {s['ties']} / {s['losses']}"


def _times(s, key):
    wall = s[key]["wall_ns"] / 1e6 / s["calls_per_path"]
    event = s[key]["event_ms"] / s["calls_per_path"]
    return f"{wall:.4f} / {event:.4f}"


def _memory(r):
    return f"{r['peak_allocated_bytes']/2**30:.3f} | {r['peak_reserved_bytes']/2**30:.3f}"


def markdown(report):
    decision = report["decision"]
    next_step = (
        "The selected paths are candidates for a separately reviewed integrated comparison."
        if decision["integration_candidate"] else
        "Both paths remain unchanged. Close this study without a speed claim."
    )
    lines = [
        "# Generated teacher and decoder comparisons",
        "",
        f"**Selected for comparison** — {NAME[decision['teacher']]} and "
        f"{NAME[decision['decoder']]}. {next_step}",
        "",
        "Four H100s compared the same generated teacher inputs. Four others compared decoder "
        "graph replay with projection refresh. Every row spans 131,072 positions. "
        "The teacher checks require identical BF16 targets across all four cards. "
        "The decoder checks cover hidden states, attention mass and gradients.",
        "",
        "## Synchronized wall decisions",
        "",
        "Ratios divide total reference time by total candidate time. A candidate must use "
        "strictly less wall time on every card and in each pooled order. Ties fail. "
        "Wins, ties and losses count paired windows from the candidate’s perspective. "
        "The four card ratios follow the same anonymous order within each study.",
        "",
        "| Role | Candidate vs reference | Pass | Four card ratios | Pooled ratio "
        "| Wins / ties / losses |",
        "|---|---|---|---|---:|---:|",
    ]
    for role, label, c in _comparisons(report):
        signal = "—" if role == "Diagnostic" else ("Yes" if c["passed"] else "No")
        cards = " / ".join(f"{r['ratios']['wall']:.6f}" for r in c["cards"])
        obs = c["all"]
        lines.append(f"| {role} | {label} | {signal} | {cards} | {obs['ratios']['wall']:.6f} "
                     f"| {_counts(obs)} |")
    lines += [
        "",
        "Capture requires a pass against native and, if cast-only passes against native, "
        "a pass against cast-only too. Staged eager measures staging cost and isolates "
        "capture at fixed staging. It cannot be selected.",
        "",
        "## Run order and both clocks",
        "",
        "First means earlier within that pair, even if another path ran before both. "
        "Durations are total wall / CUDA event milliseconds divided by complete rows. "
        "Each teacher window covers two rows per path. Each decoder window covers one. "
        "Repeated rows do not add independent cards. Events are descriptive.",
        "",
        "| Candidate vs reference | First | Windows | Rows per path | Reference ms "
        "| Candidate ms | Wall ratio | Event ratio | Wins / ties / losses |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, label, c in _comparisons(report):
        for first, obs in (
            ("Both orders", c["all"]), (c["reference"], c["orders"]["reference_first"]),
            (c["candidate"], c["orders"]["candidate_first"]),
        ):
            lines.append(
                f"| {label} | {first} | {obs['windows']} | {obs['calls_per_path']} "
                f"| {_times(obs, 'reference')} | {_times(obs, 'candidate')} "
                f"| {obs['ratios']['wall']:.6f} | {obs['ratios']['event']:.6f} | {_counts(obs)} |"
            )
    lines += [
        "",
        "## Allocator peaks and time outside measured windows",
        "",
        "Allocated and reserved peaks are maxima across cards and may occur separately. "
        "Both engines remain resident during decoder timing. Teacher windows retain both "
        "sessions and two target references. These measurements include allocator history.",
        "",
        "| Study | Phase | Path or activity | Mean outside ms per card | Allocated GiB "
        "| Reserved GiB |",
        "|---|---|---|---:|---:|---:|",
    ]
    for study in STUDIES:
        block = report[study]
        for phase in ("setup", "verification"):
            for name, obs in sorted(block["outside"][phase].items()):
                ms = obs["wall_ns"]
                value = "Unmeasured" if ms is None else f"{ms / 4e6:.3f}"
                lines.append(f"| {study} | {phase} | {name} | {value} | {_memory(obs)} |")
        for name, obs in sorted(block["timed_peaks"].items()):
            lines.append(f"| {study} | Timed | {name} | — | {_memory(obs)} |")
    lines += [
        "",
        "Decoder verification includes warmups and has no separate clock. "
        "Neither an eager decoder nor a complete training update was timed here. "
        "No training credit or authorization follows from these generated results. "
        "A new rate requires exact six-update replay with save and restart, target verification "
        "where applicable, and independent timing over 20 warmup and 100 measured updates.",
    ]
    return "\n".join(lines) + "\n"
