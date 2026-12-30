"""Extra receipt checks for the native base track before any reference execution."""

from .snapshot import ASSIGNED, CANDIDATE, NEX, REFERENCE, MODEL, NATIVE, REVISION, check, load


def checked_pair(left, right):
    """Check identical blind input and target streams with separately measured lengths."""
    for r, pin, rows, limit in (
        (left, NEX, CANDIDATE, 524288),
        (right, REFERENCE, ASSIGNED, NATIVE),
    ):
        check(
            r["state"] == "prepared" and r["tokenizer_sha256"] == pin and r["text_vocab"] == rows,
            "wrong tokenizer binding",
        )
        check(
            all(
                type(r[k]) is int
                for k in (
                    "count",
                    "clusters",
                    "eos",
                    "text_vocab",
                    "context",
                    "min_prompt",
                    "max_prompt",
                    "max_total",
                )
            )
            and r["count"] >= r["clusters"] > 0
            and 0 <= r["eos"] < rows,
            "invalid encoder fields",
        )
        check(
            0 < r["min_prompt"] <= r["max_prompt"] < r["max_total"] <= r["context"] <= limit,
            "outside native comparison",
        )
        for name in ("export_sha256", "targets_sha256", "template_sha256", "metadata_sha256"):
            pin = r[name]
            check(
                type(pin) is str and len(pin) == 64 and set(pin) <= set("0123456789abcdef"),
                "invalid stream commitment",
            )
    check(right["eos"] == 248044, "reference EOS mismatch")
    for k in (
        "count",
        "clusters",
        "suite",
        "split",
        "metadata_sha256",
        "export_sha256",
        "targets_sha256",
        "template_sha256",
    ):
        check(left[k] == right[k], "unaligned prompts, targets or denominator")
    return (left["max_total"], right["max_total"])


def check_native_panel(intent, panel):
    """An additional diagnostic. The authorized panel preflight and offline weight verification remain mandatory."""
    ref = intent["reference"]
    check(
        intent["track"] == "base"
        and ref["tokenizer"] == REFERENCE
        and ref["snapshot"]
        == dict(model=MODEL, revision=REVISION, checkpoint=load()["projected_snapshot_sha256"]),
        "wrong base track metadata",
    )
    receipts = panel["exports"]
    check(
        type(receipts) is list and receipts and all(set(r) == {NEX, REFERENCE} for r in receipts),
        "missing tokenizer receipts",
    )
    limits = [checked_pair(r[NEX], r[REFERENCE]) for r in receipts]
    return dict(
        pairs=len(limits),
        max_total_nex=max(a for a, b in limits),
        max_total_qwen=max(b for a, b in limits),
        native_qwen_limit=NATIVE,
        claim="metadata-only",
        authorized=False,
    )


def preflight_native(
    intent,
    *,
    reference_dir,
    nex_tokenizer,
    registered,
    upstream,
    handoff,
    panel,
    locked,
    registry,
    checkpoints,
):
    """Add native-only checks to the original locked long-panel preflight."""
    from . import snapshot

    check_native_panel(intent, panel)
    check(snapshot.checksum(nex_tokenizer) == NEX, "different Nex tokenizer")
    from benchmark_review.preflight import preflight

    reviewed = preflight(
        intent,
        registered=registered,
        upstream=upstream,
        handoff=handoff,
        panel=panel,
        locked=locked,
        registry=registry,
        checkpoints=checkpoints,
    )
    check(
        snapshot.verified_base(reference_dir) == intent["reference"]["snapshot"],
        "wrong local reference",
    )
    return reviewed
