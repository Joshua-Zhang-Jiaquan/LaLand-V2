"""The fixed-slot sanity check and mocked selector use only synthetic IDs."""

import json
import numpy as np
import pytest
from layout_transfer import evaluate, panel
from layout_transfer.adapters import fixed_slot, frozen_addresses
from layout_transfer.score import _validate


def test_registered_rank_flip_and_address_decomposition():
    result = evaluate(fixed_slot, baseline="lexical_first")
    method = result["methods"]
    x = method["lexical_first"]["conditions"]
    y = method["protected_first"]["conditions"]
    z = method["protected_reversed"]["conditions"]
    assert result["independent_families"] == 16 and result["cases_per_method"] == 5040
    assert all(not m["generation"] for m in method.values())
    for name in ("direct", "revision"):
        assert x[name]["counts"]["reply_first"] == 720
        assert x[name]["counts"]["address_exact"] == 144
        assert x[name]["by_layout"]["address_exact"] == [[16] * 9] + [[0] * 9] * 4
    for name in ("rival", "stale_first"):
        assert x[name]["counts"]["reply_second"] == 720
        assert x[name]["counts"]["discarded_support"] == 720
        assert z[name]["counts"]["reply_first"] == 720
        assert x[name]["counts"]["address_exact"] == 0
    assert x["stale_first"]["counts"]["stale_address"] == 144
    assert x["direct"]["address_given_reply_first"] == 0.2
    assert x["direct"]["address_given_reply_second"] is None
    assert x["indirect"]["counts"]["missed_route"] == 720
    assert y["indirect"]["counts"]["discarded_support"] == 720
    assert y["indirect"]["address_given_support"] is None
    assert z["indirect"]["counts"]["correct_without_support"] == 144
    assert x["missing"]["counts"]["full"] == 720
    assert "address_exact" not in x["missing"]["counts"]
    offset = method["lexical_first"]["within_condition"]["direct"]["offset_1_to_4_minus_0"]
    assert offset["address_exact"] == dict(delta=-1.0, ci95=[-1.0, -1.0])
    assert (
        method["protected_first"]["versus_baseline"]["indirect"]["route_complete"]["delta"] == 1.0
    )
    json.dumps(result, allow_nan=False)


def test_in_memory_adapter_with_untrained_mock_and_order_counterfactual():
    torch = pytest.importorskip("torch")
    assert torch.get_num_threads() == 1

    class Read:
        def top(self, pair):
            return pair.tokens[:, 0, 8:12]

    class Frozen:
        def reader(self, pair, **kwargs):
            return Read()

        def address(self, items):
            active = torch.tensor([i % 2 == 0 for i in range(len(items))])
            return None, torch.as_tensor(np.stack([r[1][0, 8:12] for r in items])), active

    mock = Frozen()
    prefix = np.stack([x for x, _ in list(panel._family(0))[:10]])
    panel_result = frozen_addresses(mock, companion=mock.reader)(prefix)
    assert set(panel_result) == {
        "lexical_first",
        "lexical_both",
        "lexical_selected",
        "protected_first",
        "protected_both",
        "protected_selected",
        "protected_reversed",
        "companion",
        "companion_no_rank",
    }
    for arm in panel_result.values():
        _validate(arm, prefix)
    a, b = panel_result["protected_selected"], panel_result["protected_reversed"]
    np.testing.assert_array_equal(a.pages[:, ::-1], b.pages)
    np.testing.assert_array_equal(a.used[:, 1], np.arange(10) % 2 == 0)
    mock.address = lambda items: (
        None,
        torch.zeros((len(items), 4), dtype=torch.long),
        torch.zeros(len(items), dtype=torch.bool),
    )
    with pytest.raises(ValueError, match="selector changed"):
        frozen_addresses(mock)(prefix)
