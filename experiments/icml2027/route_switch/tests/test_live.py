"""Synthetic parent scores and one-bank verification. No corpus or checkpoint input."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

import shared_reader
from confirmation_training.binding import bind
from evaluation import development as dev
from route_switch import live
from route_switch.tests.test_runtime import autocast, source
from signature_dev.decisions import Observer


def clean(label):
    q = live.QUERIES[label]
    row = live._blank()
    row.update(queries=q, accepted=1, rejected=q - 1)
    row.update({k: q * v for k, v in {**live.BANK, **live.WORK}.items()})
    return row


@torch.inference_mode()
def test_linked_original_offsets_and_shifted_target_losses():
    engines, x = source()
    m, reader, signature, gate = engines
    observer = Observer(reader, signature, gate)
    info = dict(domain=live.linked_dev.LANGUAGES[0], task="span", id=20)
    tokens = x[0].numpy().astype("<u4")
    annotations = [dict(answer=(a, a + 4 - j % 2)) for j, a in enumerate(range(512, 1024, 32))]
    args = info, tokens, annotations
    with autocast(True):
        native, protected = [
            dict(
                info,
                answers=shared_reader.document(
                    m, r, tokens, annotations, "span", 212000, route=route
                ),
            )
            for route, r in (("native", reader), ("protected", observer))
        ]
        flags = [trace[-1][0] for trace in observer.traces]
        row = live.run_unit(*engines, "linked", args, native, protected, flags)
        with pytest.raises(ValueError, match="unpaired"):
            live.run_unit(*engines, "linked", args, dict(native, id=22), protected, flags)
    assert 0 < row["accepted"] == sum(d.lookup for d in flags) < 16
    assert row["rejected"] + row["accepted"] == 16
    assert row["mismatched_queries"] == 0
    assert row["max_first_nll_error"] == row["max_causal_nll_error"] == 0.0
    assert row["gate_id_pages"] == row["copy_id_pages"] == 32
    assert row["bank_preparations"] == row["index_queries"] == 16
    assert row["reveal_rounds"] == 64 and row["generated_slots"] == 512
    for k in ("first", "exact"):
        expected = sum(
            (p["mixed"] if f.lookup else n["native"])[k]
            for n, p, f in zip(native["answers"], protected["answers"], flags, strict=True)
        )
        assert row[k] == expected


@torch.inference_mode()
def test_single_fresh_streams_and_mismatches_retained():
    engines, x = source()
    m, reader, signature, gate = engines
    observer = Observer(reader, signature, gate)
    prefix = x[0, :512].numpy().astype("<u4")
    target = x[0, 512:516].numpy().astype("<u4")
    identity = dict(domain=live.linked_dev.LANGUAGES[1], id=5)
    names = live.panel.CONDITIONS
    examples = identity, [prefix] * 6, [target] * 6
    panel = SimpleNamespace(CONDITIONS=names, inputs=lambda *args: examples)
    instances = []

    def fresh(*params):
        instances.append(len(instances))
        return live.runtime.Stream(*params)

    run = bind(live.run_unit, panel=panel, runtime=SimpleNamespace(Stream=fresh))
    with autocast(True):
        reports = []
        for route, r in (("native", reader), ("protected", observer)):
            stream = shared_reader.Stream(m, r, route).commit(dev._tensor(m, prefix[None]))
            score = shared_reader.score(stream.prepare(9025), dev._tensor(m, target))
            reports.append(dict(identity=identity, scores={k: deepcopy(score) for k in names}))
        flags = [observer.traces[0][-1][0]] * 6
        assert flags[0].lookup
        args = (None, 1, 5)
        ok = run(*engines, "single", args, *reports, flags)
        assert len(instances) == ok["queries"] == ok["accepted"] == 6
        assert ok["mismatched_queries"] == 0
        # Alter one comparison record after generation of the expected scores.
        a, b = reports
        a["scores"][names[0]]["pair"] = [1, 2]
        b["scores"][names[0]]["pair"] = [1, 3]
        score = b["scores"][names[0]]["mixed"]
        for k in ("exact", "first"):
            score[k] = 1 - score[k]
        score["first_nll"] += 0.125
        score["causal_nll"] += 0.5 * live.TOLERANCE
        flags[0] = replace(flags[0], key=bytes(16))
        failed = run(*engines, "single", args, *reports, flags)
    assert failed["mismatched_queries"] == 1
    for field in (
        "lexical_pair",
        "protected_pair",
        "chosen_pair",
        "decision",
        "exact",
        "first",
        "first_nll",
    ):
        assert failed[field + "_mismatches"] == 1
    assert failed["max_first_nll_error"] == pytest.approx(0.125)
    assert failed["causal_nll_mismatches"] == 0
    report = live.summarize([clean("linked")] * 32, [ok] * 39 + [failed])
    assert not report["passed"] and not report["single"]["passed"] and report["linked"]["passed"]
    assert report["overall"]["mismatched_queries"] == 1
    assert report["overall"]["max_first_nll_error"] == failed["max_first_nll_error"]


def test_complete_aggregate_and_bank_discrepancy():
    linked, single = [clean("linked") for _ in range(32)], [clean("single") for _ in range(40)]
    single[0]["max_causal_nll_error"] = live.TOLERANCE
    report = live.summarize(linked, single)
    assert report["passed"] and report["overall"]["queries"] == 752
    assert report["overall"]["accepted"] == 72
    assert report["overall"]["key_pages"] == report["overall"]["value_pages"] == 3 * 752
    assert report["overall"]["pointer_extra_lookups"] == 752
    linked[0].update(bank_preparations=17, bank_mismatches=1, mismatched_queries=1)
    report = live.summarize(linked, single)
    assert not report["passed"] and not report["linked"]["passed"] and report["single"]["passed"]
    with pytest.raises(ValueError):
        live.summarize(linked[:-1], single)
    with pytest.raises(ValueError):
        live.summarize(linked, single + [single[0]])


@pytest.mark.parametrize(
    "change",
    [
        {"queries": 15},
        {"key_pages": 0},
        {"gate_id_pages": 31},
        {"max_first_nll_error": float("nan")},
        {"max_causal_nll_error": 2e-5},
        {"mismatched_queries": 1},
        {"first": True},
        {"accepted": 2},
        {"raw": []},
        {"decision_mismatches": 1},
    ],
)
def test_reject_invalid_progress(change):
    with pytest.raises(ValueError):
        live.check_unit("linked", dict(clean("linked"), **change))
