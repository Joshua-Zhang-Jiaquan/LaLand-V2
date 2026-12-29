"""One full generated roster per track, plus adversarial custody and alignment edits."""

from contextlib import contextmanager
from copy import deepcopy
import json
import re

import pytest

from benchmark_adapters.render import CHOICE, canonical, digest as sha256
from benchmark_review.tests.synthetic import CANARY, repin
from evaluation.long_context import digest
from short_review import preflight as p
from short_review.review import _witness, review
from .synthetic import callbacks, make


@pytest.fixture(scope="module")
def transfer():
    return make()


def test_generated_base_panel_transfer_and_denominators(transfer):
    args, sources, cells = transfer
    events = []
    result = review(**args, **callbacks(sources, cells, events))
    assert result["fixture"] and result["review_required"] and not result["all_rows_included"]
    assert result["coverage"] == "declared_subset"
    assert result["conditional_on_single_seed"] and result["seeds"] == [45]
    assert (
        not result["source_provenance_verified_here"]
        and not result["model_execution_verified_here"]
    )
    assert result["track"] == "base" and result["draws"] == 10000
    assert len(result["suites"]) == len(p.SUITES) == 14
    assert [e for e in events if type(e) is str] == list(p.SUITES)
    assert len(events) == 14 + 84 and len(set(events)) == len(events)
    suites = {r["suite"]: r for r in result["suites"]}
    for name, out in suites.items():
        assert out["evaluated"] + out["excluded_rows"] == out["source_rows"]
        assert out["metric"] == (
            "literal_label_accuracy" if name in CHOICE else "normalized_exact_answer"
        )
        assert (
            not out["batch_disagreements"] and out["external_credit_differs_from_literal"] is None
        )
        if name == "math_500":
            assert out["evaluated"] == 500 and out["excluded_rows"] == 0
            continue
        assert out["independent_units"] == 3 and out["evaluated"] == 6
        for scores in out["batches"].values():
            # Four questions on one source, two more on distinct sources.
            assert scores["candidate"]["credit"]["estimate"] == pytest.approx(4 / 6)
            assert scores["candidate"]["full_credit_counts"] == [4]
            assert scores["qwen"]["candidate_minus_role"]["estimate"] == pytest.approx(2 / 6)
            assert scores["qwen"]["shared_across_seeds"] and "by_seed" not in scores["qwen"]
    assert suites["ceval"]["split"] == "val"
    assert suites["hellaswag"]["source_rows"] == 10042
    assert suites["cmath"]["source_rows"] == suites["cmmlu"]["source_rows"] == 6
    text = json.dumps(result, allow_nan=False)
    assert CANARY not in text and not re.search("[a-f0-9]{64}", text)
    assert all(
        f'"{k}"' not in text
        for k in ("prompt", "source_id", "answers", "checkpoint", "promotion", "official")
    )


def test_post_three_seed_external_partial_credit_batch_change():
    args, sources, cells = make("post", "confirmation", "gpu_hours", external=True, drift=True)
    events = []
    result = review(**args, **callbacks(sources, cells, events))
    assert result["track"] == "post" and result["basis"] == "gpu_hours"
    assert result["seeds"] == [42, 43, 44] and not result["conditional_on_single_seed"]
    assert len(set(events)) == len(events) == 14 + 196
    assert sum(isinstance(x, tuple) and x[2] == "qwen" for x in events) == 28
    for out in result["suites"]:
        assert out["metric"] == "normalized_credit"
        assert out["batch_disagreements"] == ["candidate"]
        scores = out["batches"]["1"]
        assert len(scores["qwen"]["credit_sums"]) == 1
        assert len(scores["candidate"]["credit_sums"]) == 3
        if out["suite"] in CHOICE:
            assert not out["external_credit_differs_from_literal"]
            assert scores["candidate"]["credit"]["estimate"] == pytest.approx(10 / 18)
            assert scores["candidate"]["full_credit_counts"] == [4, 4, 2]
            assert scores["hybrid"]["candidate_minus_role"]["estimate"] == pytest.approx(2 / 18)
            assert scores["qwen"]["candidate_minus_role"]["estimate"] == pytest.approx(4 / 18)
        else:
            assert out["external_credit_differs_from_literal"]
            assert scores["qwen"]["changed_literal_credits"] == [out["evaluated"]]
            assert scores["candidate"]["full_credit_counts"] == [0, 0, 0]
            if out["suite"] == "gsm8k":
                assert scores["candidate"]["credit_sums"] == pytest.approx([3.5, 3.5, 2.5])
    assert CANARY not in json.dumps(result)


@pytest.mark.parametrize(
    "mode",
    [
        "stolen_checkpoint",
        "wrong_prompt_pin",
        "missing_batch",
        "extra_seed",
        "math_subset",
        "missing_suite",
        "omitted_row",
        "handoff",
        "wrong_track",
        "post_reuse",
        "changed_budget",
        "missing_encoder",
        "mixed_source",
        "count_as_full",
        "changed_run_id",
        "changed_clock",
        "reference_reuse",
        "duplicate_split",
    ],
)
def test_fail_closed_before_read(transfer, mode):
    base, sources, cells = transfer
    args = deepcopy(base)
    intent, panel = args["intent"], args["panel"]
    model = panel["models"]["45"]["candidate"]
    if mode == "stolen_checkpoint":
        model["training"]["checkpoint"] = model["checkpoint"] = digest("different saved weights")
    elif mode == "wrong_prompt_pin":
        panel["sources"]["cmmlu"]["cases"] = digest("changed witnesses")
    elif mode == "missing_batch":
        args["evidence"]["cells"].pop("0/shared/qwen/8")
    elif mode == "extra_seed":
        args["evidence"]["cells"]["0/45/qwen/8"] = {}
    elif mode == "math_subset":
        intent["counts"]["math_500"] = [5000, 4500]
    elif mode == "missing_suite":
        intent["templates"].pop("cmath")
    elif mode == "omitted_row":
        intent["counts"]["mmlu"][1] += 1
    elif mode == "handoff":
        args["handoff"]["approved_for_transfer"] = False
    elif mode == "wrong_track":
        intent["reference"]["snapshot"] = intent["references"]["post"]
    elif mode == "post_reuse":
        model["post_training"] = dict(data=digest("data"), protocol=digest("protocol"), tokens=2)
    elif mode == "changed_budget":
        model["training"]["step"] -= 1
    elif mode == "missing_encoder":
        panel["exports"]["mmlu"].pop(model["tokenizer"])
    elif mode == "mixed_source":
        panel["exports"]["gsm8k"][model["tokenizer"]]["targets_sha256"] = digest("changed target")
    elif mode == "count_as_full":
        intent["coverage"] = "full_split"
    elif mode == "changed_run_id":
        model["training"]["run_id"] = "unauthorized-run"
    elif mode == "changed_clock":
        intent["basis"] = "gpu_hours"
        model["training"]["hours"] = 102.01
    elif mode == "reference_reuse":
        intent["references"]["post"]["checkpoint"] = intent["reference"]["snapshot"]["checkpoint"]
    else:
        panel["exports"]["arc_easy"] = panel["exports"]["arc_challenge"]
    repin(args)
    if mode != "stolen_checkpoint":
        args["checkpoints"] = p.checkpoint_pin(intent, panel["training_review"], panel["models"])
    events = []
    with pytest.raises(ValueError, match="before witness access"):
        review(**args, **callbacks(sources, cells, events))
    assert not events


@pytest.mark.parametrize(
    "mode",
    ["wrong_label", "display", "duplicate", "dropped_exclusion", "source", "cluster", "key_field"],
)
def test_order_and_rendered_bytes(transfer, mode):
    base, sources, _ = transfer
    args = deepcopy(base)
    name = p.SUITES[0]
    intent, panel = args["intent"], args["panel"]
    lines = sources[name].splitlines(keepends=True)
    row = json.loads(lines[0])
    if mode == "wrong_label":
        row["answer"] = 1
    elif mode == "display":
        row["fields"]["options"].reverse()
    elif mode == "duplicate":
        row["source_id"] = json.loads(lines[1])["source_id"]
    elif mode == "dropped_exclusion":
        lines.pop()
    elif mode == "source":
        row["source_id"] = "substituted"
    elif mode == "cluster":
        row["cluster"] = "substituted"
    else:
        row["fields"]["correct_answer"] = row["answer"]
    lines[0] = canonical(row) + b"\n"
    panel["sources"][name]["cases"] = sha256(b"".join(lines[:6]))
    _, variants = p.verify_intent(
        intent, registered=args["registered"], upstream=args["upstream"], handoff=args["handoff"]
    )
    with pytest.raises(ValueError) as err:
        _witness(lines, variants[0], panel, intent["counts"][name])
    if mode in ("wrong_label", "display"):
        assert "rendered prompt" in str(err.value)


def test_official_choice_must_agree_with_literal_decision():
    args, sources, cells = make(external=True, conflict="choice")
    events = []
    with pytest.raises(ValueError, match="private short-panel replay rejected"):
        review(**args, **callbacks(sources, cells, events))
    assert events == [p.SUITES[0], (0, 45, "candidate", 1)]


def test_custody_errors_sanitized(transfer):
    args, sources, cells = transfer
    events = []

    @contextmanager
    def denied(*address):
        raise RuntimeError(CANARY)
        yield

    with pytest.raises(ValueError) as err:
        review(**args, **(callbacks(sources, cells, events) | dict(reader=denied)))
    assert CANARY not in str(err.value) and err.value.__context__ is None
    assert events == [p.SUITES[0]]


def test_same_math_answer_cannot_receive_two_different_credits():
    args, sources, cells = make(external=True, conflict="math")
    events = []
    with pytest.raises(ValueError, match="private short-panel replay rejected"):
        review(**args, **callbacks(sources, cells, events))
    assert events[-1] == (p.SUITES.index("gsm8k"), 45, "candidate", 8)


def test_full_split_declares_no_exclusions(transfer):
    args = deepcopy(transfer[0])
    intent = args["intent"]
    intent["coverage"] = "full_split"
    for row in intent["counts"].values():
        row[1] = 0
    seeds, variants = p.verify_intent(
        intent, registered=digest(intent), upstream=args["upstream"], handoff=args["handoff"]
    )
    assert seeds == (45,) and tuple(v.suite for v in variants) == p.SUITES
    repin(args)
    events = []
    with pytest.raises(ValueError, match="before witness access"):
        review(**args, **callbacks(transfer[1], transfer[2], events))
    assert not events


@pytest.mark.parametrize("mode", ["same_as_base", "token_budget", "post_data", "mix_base_and_post"])
def test_post_training_cannot_change_across_roles(mode):
    args, sources, cells = make(track="post")
    m = args["panel"]["models"]["45"]["hybrid"]
    if mode == "same_as_base":
        m["checkpoint"] = m["training"]["checkpoint"]
    elif mode == "token_budget":
        m["post_training"]["tokens"] += 1
    elif mode == "post_data":
        m["post_training"]["data"] = digest("preferential fine-tuning")
    else:
        del m["post_training"]
    repin(args)
    args["checkpoints"] = p.checkpoint_pin(
        args["intent"], args["panel"]["training_review"], args["panel"]["models"]
    )
    events = []
    with pytest.raises(ValueError, match="before witness access"):
        review(**args, **callbacks(sources, cells, events))
    assert not events
