"""Rebuild the public, case-free width report with the standard library."""

import json
from collections import Counter
from dataclasses import asdict

from continuity import TASKS
from decoder_layout import traffic
from stream_geometry.audit import VOCAB, audit

from . import GROUP, ROLES, SEGMENT, STAGES, TILE, calls, check, phases, rates
from .evidence import evidence, load


def exposure(stage, raw):
    """Global credited update opportunities. No duplicated profile or restart work."""
    n = stage.width
    steps = stage.end - stage.start + 1
    tasks = Counter(TASKS[i % 20] for i in range((stage.start - 1) * 4, stage.end * 4))
    labels = raw["synthetic_answer_ce_tokens"]
    check(
        (raw["first_step"], raw["last_step"], raw["width"]) == (stage.start, stage.end, n)
        and (raw["plain_rows"], raw["synthetic_rows"]) == (12 * steps, 4 * steps)
        and raw["synthetic_rows_by_task"] == tasks
        and raw["physical_positions"] == steps * 16 * n
        and raw["plain_ce_tokens"] == steps * 12 * n
        and type(labels) is int
        and raw["total_ce_tokens"] == steps * 12 * n + labels,
        "changed stage summary",
    )
    # Non-math rows have 64 targets. A math row contributes 16..352 targets,
    # all in its last segment. Bound extra 256-tiles without assuming a tokenizer.
    m = tasks["math"]
    q = labels - 64 * (4 * steps - m)
    check(16 * m <= q <= 352 * m, "impossible math answer count")
    least = max(0, (q - 256 * m + 95) // 96)
    most = min(m, (q - 16 * m) // 241)
    tiles = steps * (12 * n // TILE + 4)
    return dict(
        steps=steps,
        positions=16 * steps * n,
        answers=labels,
        targets=12 * steps * n + labels,
        active_forward_tiles=[tiles + least, tiles + most],
        empty_forward_tiles=steps * 4 * (n // SEGMENT - 1),
    )


def archive(spec, mode):
    """One streamed row. Count materialized concat outputs and padded gather lanes."""
    cuts = spec["cuts"]
    if mode == "prefill":
        visits = list(range(1, cuts + 1))
        data = spec["forward"]
    else:
        visits = list(range(1, cuts + 1)) * 2
        if mode == "omit_last_per_group" and cuts > GROUP:
            visits.extend(i for i in range(1, cuts + 1) if i % GROUP)
        data = spec["segment_visit_scenarios"][mode]
    # Adding one segment is binary carry propagation. Afterward there
    # is one archive chunk per set bit in the new prefix length.
    chunks = sum(i.bit_count() for i in visits)
    merged = sum(2 * ((i & -i) - 1) for i in visits)
    blocks = SEGMENT // 32
    check(
        data["segment_visits"] == len(visits)
        and data["raw_gather_bytes"] == chunks * blocks * 63 * 16 * 4,
        "archive recurrence mismatch",
    )
    result = {k: data[k] for k in ("segment_visits", "sorted_events", "posting_snapshot_bytes")}
    result["kv_and_id_merge_bytes"] = merged * SEGMENT * (4 * 128 + 4)
    if mode == "prefill":
        check(
            result["kv_and_id_merge_bytes"] == spec["shared_archive"]["merge_kv_and_raw_bytes"],
            "merge recurrence mismatch",
        )
    else:
        # One query ID page, 62 posting pages, two ID pages for the copy
        # head. The shared exact bank gathers three K and three V pages.
        result.update(
            blocks=blocks * len(visits),
            posting_probes=data["posting_probes"],
            lexical_token_comparisons=data["native_token_comparisons"],
            kv_and_id_gather_bytes=chunks * blocks * 16 * (3 * 128 * 4 + 65 * 4),
        )
    return result


def rank(width, cuts, extra, family, *, joint=False, retain=False, cast=False):
    """One PP rank. Same layer counts on LP, PL and LL, different CE work."""
    shape = traffic(family + "1", width)
    parts = calls(
        shape["layers"],
        2 * cuts,
        2 * extra,
        2 * width // TILE,
        2 * extra * SEGMENT // TILE,
        joint=joint,
        retain=retain,
    )
    totals = Counter(parts["forward"]) + Counter(parts["backward"])
    return dict(
        segment=totals["segment"],
        nonzero=totals["nonzero"],
        layouts=totals["layouts"],
        score_fills=totals["score_fill"],
        gradient_fills=totals["gradient_fill"],
        ce=totals["ce"],
        table_casts=2 if cast else totals["ce"],
    )


def projected(stage, raw):
    n = stage.width
    schedule = exposure(stage, raw)
    spec = audit(n)
    cuts = spec["cuts"]
    extra = cuts - spec["groups"] if spec["outer_checkpoint"] else 0
    outer_n = extra * SEGMENT
    archive_data = spec["shared_archive"]
    result = dict(
        scheduled=schedule,
        cuts=cuts,
        groups=spec["groups"],
        pages=n // 16,
        per_row=dict(
            terminal_kv_and_id_bytes=archive_data["terminal_kv_bytes"]
            + archive_data["terminal_raw_id_bytes"],
            prefill=archive(spec, "prefill"),
            nested=archive(spec, "omit_last_per_group"),
            direct=archive(spec, "bypass_outer"),
            boundary_kv_and_posting_bytes={
                mode: v["kv_bytes"] + v["posting_bytes"]
                for mode, v in archive_data["boundaries"].items()
                if mode != "with_group_rebuild"
            },
        ),
        two_plain_rank={},
        scheduled_matrix={},
        input_bytes_per_rank=2 * 9 * n,
    )
    for family in ("F", "H"):
        options = {
            "native": rank(n, cuts, extra, family),
            "joint_native": rank(n, cuts, extra, family, joint=True),
            "joint_both": rank(n, cuts, extra, family, joint=True, retain=True, cast=True),
        }
        if extra:
            options["outer_cast"] = rank(n, cuts, 0, family, cast=True)
            options["outer_both"] = rank(n, cuts, 0, family, cast=True, retain=True)
        result["two_plain_rank"][family] = options
    for arm in ROLES:
        r = rates(arm)
        parts = phases(
            r,
            schedule["positions"],
            schedule["targets"],
            outer_n * 16 * schedule["steps"],
            outer_n * 12 * schedule["steps"],
        )
        # In an early-stop pattern the final sparse cut is never in outer.
        total = sum(parts.values())
        result["scheduled_matrix"][arm] = dict(
            phases=parts,
            nested=total,
            full_outer_scenario=total - parts["outer"] + (parts["forward"] if extra else 0),
            joint_both=total - parts["inner"],
            direct_cast=total - parts["outer"],
            direct_both=total - parts["outer"] - parts["inner"],
        )
    return result


def report():
    exposure_rows = load("continuity/exposure.json")["scheduled_including_prefix"]
    return dict(
        scope="cycle four 200M structural counts per reader, omit last per group unless marked",
        measured_order=[16384, 65536],
        cross_checks=evidence(),
        matrix_rates={arm: asdict(rates(arm)) for arm in ROLES},
        fp32_trainable_gradient_bytes_per_rank=4 * 200526883,
        logical_bytes_per_vocabulary_cast=6 * VOCAB * 256,
        score_tensor_bytes=traffic("F1", 65536)["score_bytes_per_layer"],
        joint_mask_bytes=traffic("F1", 65536)["joint_mask_bytes_per_segment"],
        widths={
            str(row.width): projected(row, exposure_rows[str(row.width)]) for row in STAGES[1:]
        },
    )


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
