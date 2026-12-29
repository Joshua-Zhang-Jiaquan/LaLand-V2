"""Public receipts, arm accounting and paired evidence. No panel loader."""

import pytest

from signature_dev import public


def test_generation_and_scope():
    record = public.load()
    assert public.generation(record)
    assert not record["source"]["eligible_for_nomination"]


@pytest.mark.parametrize(
    "path",
    [
        "source/draws",
        "source/eligible_for_nomination",
        "results/coverage/linked/lookup/seen",
        "results/coverage/single/affine/distinct",
        "results/conditions/removed/queries",
        "results/totals/linked/lookup_minus_neural_wins",
        "results/totals/linked/lookup_correct_address",
        "results/totals/single/lookup_exact",
        "results/tasks/update/lookup_minus_always_losses",
        "results/tasks/related/lookup",
        "results/linked/overall/metrics/exact/cells/lookup/estimate",
        "results/linked/tasks/math/metrics/causal_nll/cells/neural/estimate",
        "results/linked/domains/english/metrics/first/contrasts/lookup_minus_affine/estimate",
        "results/single/net/metrics/net_exact/contrasts/lookup_minus_neural/estimate",
    ],
)
def test_reject_change(path):
    record = public.load()
    x = record
    parts = path.split("/")
    for key in parts[:-1]:
        x = x[key]
    x[parts[-1]] += 1
    with pytest.raises(ValueError):
        public.generation(record)
