"""No model, private inputs or saved outcomes."""

from types import SimpleNamespace

import pytest

from route_results import direct, unit_check as u


def sample(label):
    linked = label == "linked"
    n = 16 if linked else 6
    names = tuple("abcdef")
    flags = [SimpleNamespace(lookup=i % 2 == 1) for i in range(n)]
    left = [dict(native=dict(first=1, exact=int(i == 2))) for i in range(n)]
    right = [dict(mixed=dict(first=0, exact=int(i == 3))) for i in range(n)]
    if linked:
        a, b = dict(answers=left), dict(answers=right)
    else:
        a, b = (dict(scores=dict(zip(names, group, strict=True))) for group in (left, right))
    ref = u.expected(label, a, b, flags, names)
    assert ref == dict(documents=1, queries=n, accepted=n // 2, joint_first=n // 2, joint_exact=2)
    row = {k: 0 for k in direct._MISMATCHES}
    row.update(
        queries=n,
        accepted=n // 2,
        rejected=n // 2,
        first=n // 2,
        exact=2,
        mismatched_queries=0,
        max_first_nll_error=1e-6,
        max_causal_nll_error=0.0,
    )
    row.update({k: v * n for k, v in {**direct._BANK, **direct._WORK}.items()})
    return label, row, ref


def fixture():
    rows = [sample("linked" if i < 32 else "single") for i in range(72)]
    summary = dict(tolerance_nats=1e-5, passed=True)
    for label, group in (("linked", rows[:32]), ("single", rows[32:]), ("overall", rows)):
        totals = dict(units=len(group), passed=True)
        for key in group[0][1]:
            reduce = max if key.startswith("max_") else sum
            totals[key] = reduce(r[key] for _, r, _ in group)
        summary[label] = totals
    return rows, summary


def test_full_and_short():
    rows, summary = fixture()
    u.verify(rows, summary)
    with pytest.raises(ValueError):
        u.verify(rows[:-1], summary)


@pytest.mark.parametrize("key", ("first", "exact", "accepted", "value_pages"))
def test_offsetting_changes_in_two_units(key):
    rows, summary = fixture()
    rows[0][1][key] += 1
    rows[1][1][key] -= 1
    with pytest.raises(ValueError):
        u.verify(rows, summary)


def test_summaries_use_max_error():
    rows, summary = fixture()
    rows[-1][1]["max_first_nll_error"] *= 2
    with pytest.raises(ValueError):
        u.verify(rows, summary)
