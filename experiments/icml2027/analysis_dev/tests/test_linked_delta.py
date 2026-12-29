"""Small deterministic checks for the paired linked-answer comparison."""

from copy import deepcopy
import pytest
from analysis_dev.linked_delta import linked_effects


def support():
    docs = []
    for d in range(32):
        answers = []
        for q in range(16):
            scores = dict(first_nll=3.0, causal_nll=2.0, exact=0)
            answers.append(
                dict(
                    query=q,
                    selected=0,
                    pages=1 + q % 2,
                    tokens=4 - int(d * 16 + q < 49),
                    learned=scores,
                    oracle=scores.copy(),
                )
            )
        docs.append(
            dict(domain=d // 16, id=d % 16, task=d % 4, fingerprint=f"row{d}", answers=answers)
        )
    return docs


def test_paired_weighting_and_oracle_isolation():
    base = support()
    treatment = deepcopy(base)
    for doc in treatment:
        for q in doc["answers"]:
            q["learned"]["first_nll"] += 0.25
            q["selected"] = 1
    treatment[0]["answers"][0]["learned"].update(causal_nll=1.0, exact=1)
    delta = linked_effects(treatment, base, draws=500)
    assert delta["page_recall"]["estimate"] == pytest.approx(512 / 768)
    assert delta["learned_causal_nll"]["estimate"] == pytest.approx(-3 / 1999)
    assert delta["learned_exact"]["estimate"] == 1 / 512
    assert delta["learned_first_nll"]["ci95"] == [0.25, 0.25]
    assert delta["oracle_causal_nll"]["ci95"] == [0, 0]
    assert delta == linked_effects(treatment, base, draws=500)


@pytest.mark.parametrize(
    "key",
    [
        "fingerprint",
        "id",
        "task",
        "query",
        "tokens",
        "pages",
        "oracle",
        "strata",
        "inventory",
        "duplicate",
    ],
)
def test_paired_rows_must_match(key):
    base = support()
    variant = deepcopy(base)
    row = variant[0]
    if key in ("fingerprint", "id", "task"):
        row[key] = "mismatch"
    elif key == "oracle":
        del row["answers"][0][key]
    elif key == "strata":
        for docs in (variant, base):
            docs[0]["task"] = 2
    elif key == "inventory":
        for docs in (variant, base):
            docs[0]["answers"][0]["tokens"] = 4
    elif key == "duplicate":
        for docs in (variant, base):
            docs[1] = docs[0]
    else:
        row["answers"][0][key] += 1
    with pytest.raises(ValueError):
        linked_effects(variant, base, draws=5)


def test_missing_route_is_unobserved():
    controls = support()
    for doc in controls:
        for q in doc["answers"]:
            q["selected"] = None
    result = linked_effects(controls, support(), draws=10)
    assert "page_recall" not in result and "learned_causal_nll" in result
    controls[-1]["answers"][-1]["selected"] = 0
    with pytest.raises(ValueError, match="mixed route"):
        linked_effects(controls, support(), draws=10)
