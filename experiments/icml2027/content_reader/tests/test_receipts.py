"""Generated score records only. No development document or real checkpoint access."""

from copy import deepcopy
from unittest.mock import patch

import pytest

from content_reader import development, panel, receipts, replay, report
from evaluation import development as dev, linked


def synthetic_answer(length, stale=False):
    item = dict(
        tokens=length,
        valid_candidates=10,
        standalone_active=length,
        standalone_exact=1,
        target_supported=1,
        mean_gate=0.25,
    )
    for mode in panel.MODES:
        item[mode] = dict(
            first_nll=0.5, causal_nll=0.4, masked_nll=0.4, first=1, exact=int(mode == "frozen")
        )
        if stale:
            item[mode]["stale"] = 0
    return item


def synthetic_inventory():
    docs = []
    short = 49
    for d, j, task in linked._inventory():
        rows = []
        for q in range(16):
            need = 2 if task in ("math", "related") else 1
            n = 4
            if task == "math" and short:
                short -= 1
                n = 3
            rows.append(
                dict(
                    synthetic_answer(n, task == "update"),
                    query=q,
                    pages=need,
                    selected=need,
                    shortlist=need,
                    region=need,
                    candidate=need,
                    first_required=1,
                    first_evidence=1,
                    reply_first=None if task == "math" else int(task != "related"),
                    stale_page=0,
                    stale_first=0 if task == "update" else None,
                )
            )
        docs.append(
            dict(
                domain=dev.DOMAINS[d],
                id=j,
                task=task,
                fingerprint=report.digest(["fake", d, j]),
                answers=rows,
            )
        )
    cases = []
    language = []
    for d, domain in enumerate(dev.DOMAINS):
        for j in range(64):
            parts = {}
            for k, n in zip(panel.SCOPES, (256, 32, 224), strict=True):
                parts[k] = dict(
                    tokens=n,
                    active=0 if k == "untrained" else 32,
                    **{mode: dict(nll=4.0, masked=3.0, accuracy=0.25) for mode in panel.MODES},
                )
            language.append(
                dict(
                    domain=domain,
                    id=j,
                    source=report.digest(["doc", d, j]),
                    suffix=report.digest(["end", d, j]),
                    short=parts,
                    long=deepcopy(parts),
                )
            )
            if d >= 2 or j >= 20:
                continue
            ident = dict(
                domain=domain,
                id=j,
                page=0,
                offset=j % 4 + 1,
                **{
                    k: report.digest([k, d, j])
                    for k in ("source", "shifted", "background", "target", "earlier")
                },
            )
            scores = {k: synthetic_answer(4, k == "latest") for k in panel.CONDITIONS}
            for k in ("original", "source_shift", "query_earlier"):
                scores[k].update(hit=1, reply_first=1)
            scores["original"]["same_pair_shift_exact"] = 0
            scores["query_earlier"]["same_pair"] = 1
            cases.append(dict(identity=ident, scores=scores))
    return dict(linked=docs, language=language, bindings=cases)


def checkpoint(name, method):
    ident = dict(
        arm=name,
        model="research",
        source=receipts.TRAINER,
        evaluator=receipts.EVALUATOR,
        copy_dim=64,
        step=512,
        parameters=199690785,
        seed=42,
        positions=268435456,
        sha256=report.digest(name),
    )
    cfg = dict(
        size="200m",
        memory="additive",
        retrieval=method,
        supervision="none" if method == "lexical" else "evidence",
        copy_dim=64,
        adjusted=True,
        correction="surviving",
        decoder="diffusion",
        hierarchy=True,
    )
    recipe = dict(
        id=name,
        architecture=cfg,
        seed=42,
        model="research",
        router_weight=0.0 if method == "lexical" else 0.05,
    )
    return receipts.checkpoint(ident, method, recipe)


def test_frozen_source_constraint_and_checkpoint_allowlist():
    assert development.identity("research") == receipts.TRAINER
    receipts.sources()
    item = checkpoint("s17-lexical-s42", "lexical")
    for key, val in (
        ("step", 128),
        ("arm", "s18-other"),
        ("source", "a" * 64),
        ("seed", 43),
        ("copy_dim", 0),
    ):
        with pytest.raises(ValueError):
            receipts.validate(dict(item, **{key: val}))


def test_stratified_bootstrap_has_exact_document_weights():
    values = report.paired([1, 1, 2, 2], 2, lambda row: {"test": (row, 2 * row)})
    assert values == {"test": dict(estimate=0.5, ci95=[0.5, 0.5])}


def test_three_complete_receipts_reconstruct_and_reject_tampering(tmp_path):
    raw = synthetic_inventory()
    parts = [dict(rank=i, world=8, **{k: r[i::8] for k, r in raw.items()}) for i in range(8)]
    assert report.ordered(parts) == raw
    with pytest.raises(ValueError):
        report.ordered(parts[:-1])
    (tmp_path / "running").write_text("test")
    # The synthetic fixture has its own combined document commitment.
    # Restore the pinned evaluator value on exit.
    with (
        patch.object(linked, "BINDINGS", linked._commitment(raw["linked"])),
        patch.object(report, "DRAWS", 23),
    ):
        code = receipts.sources()
        entries = []
        for i, (arm, method) in enumerate(receipts.ARMS.items()):
            entries.append(
                receipts.publish(
                    tmp_path / f"{i:03d}",
                    checkpoint(arm, method),
                    raw,
                    dict(world=8, precision="bf16", peak_reserved_gib=2.0, worker_seconds=4.0),
                    code,
                )
            )
        root = receipts.seal(tmp_path, entries, code)
        verified = replay.readback(tmp_path, root)
        summary = replay.matched(verified)
        assert len(summary["anchors"]) == 3
        for result in verified:
            report_data = result["results"]
            assert report_data["linked"]["overall"]["all"]["queries"] == 512
            assert report_data["linked"]["overall"]["all"]["tokens"] == 1999
            assert report_data["linked"]["paired"]["frozen_minus_learned_exact"]["estimate"] == 1
            assert report_data["language"]["overall"]["long"]["untrained"]["tokens"] == 57344
            assert "fingerprint" not in str(result) and "records" not in str(result)
        with pytest.raises(ValueError):
            replay.matched(verified[:2])
        with pytest.raises(ValueError):
            replay.matched([verified[0]] * 3)
        with pytest.raises(ValueError):
            replay.readback(tmp_path, "0" * 64)
        marker = tmp_path / "running"
        marker.write_text("not done")
        with pytest.raises(ValueError):
            replay.readback(tmp_path, root)
        marker.unlink()
        (tmp_path / "000/rows.json").write_text("{}")
        with pytest.raises(ValueError):
            replay.readback(tmp_path, root)


def test_safety_rejects_unsupported_changes_and_omissions():
    raw = synthetic_inventory()
    raw["language"][0]["short"]["untrained"]["frozen"]["nll"] += 0.01
    with pytest.raises(ValueError, match="untrained destination"):
        report._language(raw["language"])
    with pytest.raises(ValueError, match="binding inventory"):
        report._bindings(raw["bindings"][:-1], "indexed")
    bad = synthetic_answer(4)
    bad["standalone_active"] = 0
    with pytest.raises(ValueError):
        report._answer(bad, "lexical")
