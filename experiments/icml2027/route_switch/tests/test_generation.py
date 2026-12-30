"""Synthetic, aligned development scores only."""

import json
from dataclasses import replace

import pytest
from content_reader import panel
from evaluation import linked
from route_switch import generation as g
from signature_dev.decisions import Decision


def flag(on):
    return Decision(bytes([int(on)] + [0] * 15), True, True, not on, on)


def pair(lexical, neural, mixture, width=4, addressed=True):
    def outcome(value, first, loss):
        return dict(exact=int(value), first=first, causal_nll=loss)

    return (
        dict(tokens=width, native=outcome(lexical, 0, 5.0), mixed=outcome(False, 1, 99.0)),
        dict(
            tokens=width,
            native=outcome(neural, 1, 3.0),
            mixed=outcome(mixture, 1, 2.0),
            addressed=int(addressed),
        ),
    )


def packets():
    native, protected = (dict(linked=[], single=[]) for _ in range(2))
    decisions = []
    for domain in linked.LANGUAGES:
        for task in linked.TASKS:
            for i in range(4):
                answers = []
                for j in range(16):
                    on = j % 2 == 0
                    decisions.append(flag(on))
                    answers.append(
                        pair(
                            i == 3 if on else i < 2,
                            i >= 2,
                            i < 2 if on else i == 2,
                            4 if on else 3,
                            i != 3,
                        )
                    )
                for idx, raw in enumerate((native, protected)):
                    raw["linked"].append(
                        dict(
                            domain=domain,
                            task=task,
                            fingerprint=f"fixture-source-{domain}-{task}-{i}",
                            answers=[q[idx] for q in answers],
                        )
                    )
    for domain in linked.LANGUAGES:
        for i in range(20):
            scores = {}
            for k in panel.CONDITIONS:
                on = k in ("original", "removed") if domain == "english" else k == "latest"
                decisions.append(flag(on))
                scores[k] = pair(k == "removed", False, k == "original")
            for idx, raw in enumerate((native, protected)):
                raw["single"].append(
                    dict(
                        identity=dict(domain=domain, id=i),
                        scores={k: scores[k][idx] for k in reversed(panel.CONDITIONS)},
                    )
                )
    return native, protected, decisions


@pytest.fixture(scope="module")
def report():
    return g.apply(*packets())


def test_linked_margins_and_weighted_scores(report):
    row = report["linked"]["overall"]
    counts, metrics = row["counts"], row["metrics"]
    assert (row["documents"], row["queries"], row["answer_tokens"]) == (32, 512, 1792)
    assert [counts[k + "_exact"] for k in g.CELLS] == [192, 192, 256, 256]
    assert counts["accepted"] == counts["declined"] == 256
    assert counts["accepted_correct_address"] == 192
    assert counts["accepted_wrong_address"] == 64
    assert counts["accepted_address_accuracy"] == 0.75
    assert counts[g.PRIMARY + "_wins"] == 128
    assert counts[g.PRIMARY + "_losses"] == 64
    assert counts["joint_minus_lookup_wins"] == counts["joint_minus_lookup_losses"] == 128
    assert metrics["causal_nll"]["cells"]["joint"]["estimate"] == pytest.approx(23 / 7)
    assert metrics["first"]["cells"]["joint"]["estimate"] == 0.5
    assert set(metrics["exact"]["contrasts"]) == set(g.CONTRASTS)
    for label, effect in metrics["exact"]["contrasts"].items():
        wins, losses, ties = (counts[label + "_" + k] for k in ("wins", "losses", "ties"))
        assert wins + losses + ties == 512
        assert counts[label + "_win_rate"] == wins / 512
        assert counts[label + "_loss_rate"] == losses / 512
        assert (wins - losses) / 512 == effect["estimate"]
    assert report["linked"]["first_query"]["counts"]["accepted"] == 32
    for lang in linked.LANGUAGES:
        assert report["linked"]["domains"][lang]["queries"] == 256
        for task in linked.TASKS:
            assert report["linked"]["tasks"][task]["queries"] == 128
            assert report["strata"]["linked"][lang][task]["queries"] == 64


def test_reproduction_and_public_scope(report):
    main = report["linked"]["overall"]
    primary = main["metrics"]["exact"]["contrasts"][g.PRIMARY]
    check = report["reproduction"]
    assert primary["estimate"] == check["estimate"] == 0.125
    assert primary["ci95"] == pytest.approx(check["ci95"])
    assert check["ci95"][0] < 0.125 < check["ci95"][1]
    for patch in (dict(estimate=0), dict(ci95=[0, 0]), dict(wins=12), dict(accepted=1)):
        with pytest.raises(ValueError):
            g._verify(main, dict(check, **patch))
    raw = json.dumps(report, allow_nan=False)
    assert json.loads(raw) == report
    assert all(x not in raw for x in ("fixture-source", "fingerprint", "identity", "choice"))


def test_paired_net_and_fixed_presentation_order(report):
    data = report["single"]
    assert report["totals"]["single"]["accepted"] == 60
    for name in panel.CONDITIONS:
        assert data[name]["queries"] == 40
        for lang in linked.LANGUAGES:
            assert report["strata"]["single"][lang][name]["documents"] == 20
    assert data["latest"]["counts"]["accepted"] == 20
    assert data["unrelated"]["counts"]["accepted_address_accuracy"] is None
    assert data["net"]["counts"][g.PRIMARY + "_double_wins"] == 20
    assert data["net"]["metrics"]["net_exact"]["contrasts"][g.PRIMARY]["ci95"] == [1, 1]
    for lang, estimate in (("english", 1), ("chinese", -1)):
        net = data["net_by_language"][lang]
        assert net["metrics"]["net_exact"]["cells"]["joint"]["estimate"] == estimate


def test_ill_formed_decision_and_unpaired_scores():
    a, b = pair(True, False, False)
    for invalid in (dict(seen=False), dict(eligible=False), dict(lookup=1), dict(key=b"x")):
        with pytest.raises(ValueError):
            g._pair(a, b, replace(flag(True), **invalid))
    with pytest.raises(ValueError):
        g._pair(a, dict(b, tokens=3), flag(False))
    with pytest.raises(ValueError):
        g._pair(a, dict(b, mixed=dict(b["mixed"], causal_nll=float("nan"))), flag(False))
    native, protected, decisions = packets()
    with pytest.raises(ValueError):
        g.apply(native, protected, decisions[:-1])
    protected["single"][0]["scores"]["removed"]["tokens"] = 3
    with pytest.raises(ValueError):
        g.apply(native, protected, decisions)
    protected["single"][0]["scores"]["removed"]["tokens"] = 4
    protected["linked"][0]["fingerprint"] = "different"
    with pytest.raises(ValueError):
        g.apply(native, protected, decisions)
