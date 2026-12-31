"""Synthetic receipts only. No training inputs or private records required."""

import json
import sys

import pytest

from cycle_four import campaign, layout, long_eval
from cycle_four_audit import __main__, gates
from data import read, save
from evaluation import development as dev
from evaluation.long_context import digest
from evaluation.tests.test_development import shard


def score(width, *, fresh=False, shift=0.0):
    part = shard("ar", span=width, shift=shift)
    part["region_metric"] = "shortlist_induced_top4"
    if fresh:
        part.update(protocol=layout.VERSION, panel=layout.PANEL)
        part["rows"] = [r for r in part["rows"] if r["id"] < layout.COUNT]
    for kind in ("rows", "constructed", "trials"):
        for r in part[kind]:
            d, j = dev.DOMAINS.index(r["domain"]), r["id"]
            r["source"] = digest([fresh, kind, r["span"], d, j])
            if kind == "trials":
                slots = width // (256 if width == 524288 else 128) - 3
                pos = (
                    layout._position(layout._ordinal(d, j))
                    if fresh
                    else 128 * int((0.5 + j % 10) / 10 * slots)
                )
                r.update(gap=width - 52 - pos, first=r["exact"])
            else:
                r["suffix"] = digest([fresh, kind, d, j])
    aggregate = layout.aggregate if fresh else dev.aggregate
    return dict(aggregate([part]), world=8)


@pytest.fixture(scope="module")
def records():
    return {w: score(w) for w in gates.stages.CAPS}, score(16384, fresh=True)


@pytest.fixture
def audit(tmp_path, records):
    native, fresh = records
    cfg = campaign.Recipe(**campaign.design("F1", 120))
    out = tmp_path / cfg.id
    out.mkdir()
    ticket = dict(
        version=campaign.VERSION,
        source="a" * 64,
        release="b" * 64,
        recipes={cfg.id: digest(cfg.__dict__)},
        attempts={cfg.id: "001"},
        panel=layout.PANEL,
        cases=layout.cases(fresh),
    )
    reg = digest(ticket)
    save(tmp_path / "ticket.json", ticket)
    save(out / "canonical-8834.json", native[16384])
    for step in (10882, 11650):
        save(out / f"gate-131072-{step}.json", native[131072])
    with (out / "training.jsonl").open("w") as stream:
        for step in range(1, gates.ENDS[-1] + 1):
            row = dict(step=step, tokens=gates.TOKENS[step])
            if step == 128 or step in gates.ENDS:
                report = (
                    fresh if step <= 8834 else native[gates.stages.CAPS[gates.ENDS.index(step)]]
                )
                row.update(hours=step / 100, dev=report["causal"], dev_metric="causal")
                report = dict(report, hours=row["hours"])
                if step == 8834:
                    report["canonical_sha256"] = digest(native[16384])
                if step != 128:
                    report["promotion"] = True
                save(out / f"dev-{step}.json", report)
                save(
                    out / f"step-{step:06d}.json",
                    dict(
                        step=step,
                        tokens=row["tokens"],
                        hours=row["hours"],
                        sha256=digest(step),
                        seed=42,
                        world=8,
                        source=ticket["source"],
                        release_sha256=ticket["release"],
                        recipe=cfg.fixed(),
                    ),
                )
            print(json.dumps(row), file=stream)

    def run(step, parent=None):
        if step == 8834 and parent is None:
            parent = run(128)["chain"]
        return gates.audit(out, step, ticket=ticket, expected=reg, parent=parent)

    return out, run


def test_all_lengths(audit):
    _, run = audit
    baseline = run(128)
    assert baseline["gates"] == [] and baseline["passed"] is None
    parent = baseline["chain"]
    for step in gates.ENDS:
        result = run(step, parent)
        parent = result["chain"]
        assert result["passed"]
    assert [r["probe_131072"] for r in result["gates"]] == [
        None,
        True,
        None,
        True,
        None,
    ]
    assert result["gates"][-1]["width"] == 524288


@pytest.mark.parametrize("step", [10882, 11650])
def test_missing_extra_gate(audit, step):
    out, run = audit
    parent = None
    for end in gates.ENDS:
        if end == step:
            break
        parent = run(end, parent)["chain"]
    (out / f"gate-131072-{step}.json").unlink()
    # The frozen worker's retrospective reference routine trusts the promotion bit.
    assert long_eval.references(out, gates.ENDS.index(step) + 1)
    with pytest.raises(ValueError, match="missing or redirected"):
        run(step, parent)


def test_regressed_131k_invalidates_claimed_pass(audit):
    out, run = audit
    parent = run(8834)["chain"]
    save(out / "gate-131072-10882.json", score(131072, shift=0.2))
    with pytest.raises(ValueError, match="saved decision"):
        run(10882, parent)
    name = out / "dev-10882.json"
    save(name, dict(read(name), promotion=False))
    name = out / "step-010882.json"
    save(name, dict(read(name), blocked=10882))
    result = run(10882, parent)
    assert not result["passed"] and result["gates"][-1]["probe_131072"] is False
    with pytest.raises(ValueError, match="continued past"):
        run(11394, result["chain"])


def test_changed_previous_record(audit):
    out, run = audit
    parent = run(8834)["chain"]
    name = out / "step-008834.json"
    save(name, dict(read(name), sha256="0" * 64))
    with pytest.raises(ValueError, match="prior gate evidence"):
        run(10882, parent)


def test_swapped_probe(audit):
    out, run = audit
    parent = run(10882, run(8834)["chain"])["chain"]
    name = out / "dev-11394.json"
    changed = read(name)
    changed["trials"][1]["source"] = "0" * 64
    save(name, changed)
    with pytest.raises(ValueError, match="changed repeated"):
        run(11394, parent)


def test_development_binding(audit):
    out, run = audit
    name = out / "dev-8834.json"
    report = read(name)
    save(name, dict(report, canonical_sha256="0" * 64))
    with pytest.raises(ValueError, match="anchor"):
        run(8834)
    save(name, dict(report, hours=10))
    with pytest.raises(ValueError, match="unlinked"):
        run(8834)
    save(name, dict(report, world=4))
    with pytest.raises(ValueError, match="cycle-four evaluation"):
        run(8834)


def test_bind_initial_anchor(audit):
    out, run = audit
    initial = run(128)
    name = out / "step-000128.json"
    save(name, dict(read(name), sha256="4" * 64))
    with pytest.raises(ValueError, match="prior gate"):
        run(8834, initial["chain"])
    with pytest.raises(ValueError, match="preceding audit pin"):
        run(10882)
    with pytest.raises(ValueError, match="stage endpoint"):
        run(120)


def test_tail_positions_and_broken_timeline(audit):
    out, run = audit
    baseline = run(128)
    timeline = out / "training.jsonl"
    lines = timeline.read_text().splitlines()
    assert json.loads(lines[8833])["tokens"] - json.loads(lines[8832])["tokens"] == 15936 * 16
    row = json.loads(lines[8833])
    lines[8833] = json.dumps(dict(row, tokens=row["tokens"] + 448 * 16))
    timeline.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="wrong data cursor"):
        run(8834, baseline["chain"])


def test_original_panel_is_separate_from_fresh_anchor(audit):
    out, run = audit
    # A different 16K panel is expected. Check later short-context regression
    # against the original-panel anchor, even if fresh 16K would have passed.
    original = score(16384, shift=-0.1)
    save(out / "canonical-8834.json", original)
    name = out / "dev-8834.json"
    save(name, dict(read(name), canonical_sha256=digest(original)))
    first = run(8834)
    assert first["passed"]
    with pytest.raises(ValueError, match="unexpected 131K probe"):
        run(10882, first["chain"])
    (out / "gate-131072-10882.json").unlink()
    with pytest.raises(ValueError, match="saved decision"):
        run(10882, first["chain"])


def test_mismatched_constructed_stream_tail(audit):
    out, run = audit
    parent = run(8834)["chain"]
    name = out / "gate-131072-10882.json"
    changed = read(name)
    changed["constructed"][0]["suffix"] = "8" * 64
    save(name, changed)
    with pytest.raises(ValueError, match="changed stream suffixes"):
        run(10882, parent)


def test_cli_private_records_stay_local(audit, monkeypatch, capsys):
    out, run = audit
    ticket = out.parent / "ticket.json"
    pin = digest(read(ticket))
    args = [
        "cycle_four_audit",
        "--through",
        "128",
        "--out",
        str(out),
        "--ticket",
        str(ticket),
        "--expected",
        pin,
    ]
    monkeypatch.setattr(sys, "argv", args)
    __main__.main()
    exposed = json.loads(capsys.readouterr().out)
    assert set(exposed) == {"arm", "through", "passed", "chain", "gates"}
    assert exposed == run(128)
    args[-1] = "0" * 64
    with pytest.raises(ValueError, match="wrong registration"):
        __main__.main()
