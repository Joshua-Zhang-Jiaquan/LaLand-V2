from collections import Counter
from types import SimpleNamespace
import pytest
from analysis_dev.protected import decision, summarize, linked


def sample(a=(1, 2), b=(1, 5), **extra):
    return SimpleNamespace(
        lexical=a,
        protected=b,
        staged_pages=extra.get("staged", 7),
        posting_slots=extra.get("slots", 124),
        count_reads=extra.get("reads", 23),
    )


def test_matched_units_and_stale():
    data = {
        (d, t): [
            Counter(
                queries=16,
                required=32 if t in ("related", "math") else 16,
                gains=1,
                losses=0,
                lexical=5,
                protected=6,
            )
            for _ in range(4)
        ]
        for t in linked.TASKS
        for d in linked.LANGUAGES
    }
    summary = summarize(data)
    assert summary["overall"]["required"] == 768
    assert summary["change"]["ci95"] == [1 / 16, 1 / 16]
    r = decision(sample(), 160, [5], stale=2)
    assert (
        r["lexical_stale"]
        and r["gains"]
        and r["lexical_selected"] == 0
        and r["protected_selected"] == 1
    )
    assert decision(sample(), 160, [1, 2])["losses"] == 1


@pytest.mark.parametrize(
    "choice",
    [
        sample(b=(2, 1)),
        sample(b=(1, 1)),
        sample(b=(1, 9)),
        sample(slots=125),
        sample(reads=31),
        sample(staged=129),
    ],
)
def test_reject_nonprefix_overbudget_or_changed_rank(choice):
    with pytest.raises(ValueError):
        decision(choice, 160, [1])
