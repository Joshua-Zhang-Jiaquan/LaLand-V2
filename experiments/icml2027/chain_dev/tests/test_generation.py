from copy import deepcopy
import math
from pathlib import Path
import numpy as np
import pytest
import torch

from chain_dev import address, generate, mix, report
from chain_transfer import audit
from data import read, sha


def inputs():
    g = torch.Generator().manual_seed(42)
    ids = (torch.arange(32) % 11).view(1, 32)
    ids[0, -1] = -1
    value = torch.rand((1, 4, 32), generator=g).double()
    value[:, :, -1] = 0.
    value /= value.sum(-1, keepdim=True)
    value[:, 2] = 0.
    return mix.Mass(ids, value)


@pytest.mark.parametrize("order", [[3, 14, 0, 1, 2], [5, 31], [], [1], [0, 2, 3]])
def test_duplicate_mass_and_reveal_order(order):
    positions = torch.tensor(order, dtype=torch.long)
    p = inputs()
    logits = torch.linspace(-3, 4, 14).expand(len(order), -1).clone()
    unmodified = logits.clone()
    observed = generate.augmented(logits, p, positions)
    torch.testing.assert_close(unmodified, logits, rtol=0, atol=0)
    for row, k in enumerate(order):
        if k in (0, 1, 3):
            expected = logits[row].double().softmax(0).numpy() * .5
            for token, probability in zip(p.ids[0], p.value[0, k], strict=True):
                if token >= 0:
                    expected[token] += .5 * probability.item()
            np.testing.assert_allclose(observed[row].double().softmax(0), expected, rtol=1e-6)
        else:
            assert torch.equal(observed[row], logits[row])


def test_generation_delta_equals_teacher_forced_mixture():
    p = inputs()
    logits = torch.linspace(-75, 40, 14).expand(4, -1)
    y = torch.tensor([1, 13, 2, 3])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        rows = generate.augmented(logits, p, torch.arange(4))
    before, after = (-x.double().log_softmax(-1)[torch.arange(4), y] for x in (logits, rows))
    torch.testing.assert_close(p.nll_delta(y[None], before[None])[0], after-before, atol=1e-5, rtol=1e-6)


def test_reject_mass_on_absent_page():
    p = inputs()
    p.value[0, 0, -1] = 1e-8
    with pytest.raises(ValueError):
        generate.augmented(torch.randn(1, 14), p, torch.tensor([0]))


def observation(win=True):
    values = dict(causal_nll=3., first_nll=2., masked_nll=3., first=1)
    return dict(tokens=3, addressed=1, use_both=0, changed_companion=0,
                native=dict(**values, exact=int(not win)), mixed=dict(**values, exact=int(win)))


def test_receipt_schema_and_upper_bound():
    row = observation()
    report.validate(row, 3, False)
    for key, value in (("exact", True), ("causal_nll", math.inf),
                       ("masked_nll", 3.70), ("first_nll", -1.)):
        faulty = deepcopy(row)
        faulty["mixed"][key] = value
        with pytest.raises(ValueError):
            report.validate(faulty, 3, False)
    with pytest.raises(ValueError):
        report.validate(row, 4, False)


def test_draw_unit_is_a_document():
    result = report.group([[[observation(True)] * 128, [observation(False)] * 128]])
    assert result["paired"]["exact"]["ci95"] == [-1., 1.]
    assert result["totals"]["wins"] == result["totals"]["losses"] == 128
    assert result["totals"]["queries"] == 256


def test_address_receipt():
    f = Path(address.__file__).parent / "evidence/address.json"
    assert sha(f) == report.ADDRESS
    r = read(f)
    assert r["generation"] is False and r["split"] == "development"
    assert r["selector"] == audit.ARTIFACT and r["observer"] == sha(Path(address.__file__))
    rows = r["counts"]
    for key, n in rows["linked"].items():
        assert n == rows["first"][key] + rows["later"][key]
        assert n == sum(values[key] for k, values in rows.items() if k.startswith("task-"))
        assert n == rows["linked-english"][key] + rows["linked-chinese"][key]
