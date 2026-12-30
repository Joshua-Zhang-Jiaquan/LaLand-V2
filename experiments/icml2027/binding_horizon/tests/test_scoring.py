"""Tiny generated probes for read timing and re-verification."""

from copy import deepcopy
from unittest.mock import patch
import pytest
import torch

from binding_horizon import scoring as s, worker as w, analysis, independent
from binding_horizon.tests.test_reads import _model, _prefix, _bf16
from binding_horizon.tests.test_analysis import _panel
from evaluation import linked


def test_primary_is_independent_and_document_matched():
    records = _panel()
    stats = analysis.summarize(records)
    assert independent.verify(records, stats["primary"]) is True
    assert independent.census(records)["linked"]["overall"]
    altered = deepcopy(stats["primary"])
    altered["ci95"][0] += 0.01
    with pytest.raises(ValueError):
        independent.verify(records, altered)


def test_locations_are_based_on_the_visible_record():
    key = dict(page=112, offset=3)
    starts = [s.locations(k, key, 16352) for k in s.panel.CONDITIONS]
    assert starts == [[1792], [], [16224], [16096], [1795], [1792]]
    assert s.required("update", dict(evidence=[128, 896])) == [896]
    assert s.required("math", dict(evidence=[128, 896])) == [128, 896]
    with pytest.raises(ValueError):
        s.required("related", dict(evidence=[128, 135]))
    with pytest.raises(ValueError):
        s.locations("original", key, 16320)


@pytest.mark.parametrize(
    "matches,task,n", [((0, 5), "math", 3), ((6, 7), "latest", 4), ((0, 6), "update", 4)]
)
@torch.inference_mode()
def test_predictions_precede_scoring_and_native_replicates(matches, task, n):
    model = _model()
    pages = _prefix(matches)
    cut = pages.numel()
    target = torch.arange(n)
    stale = torch.arange(4) + 8 if task in ("update", "latest") else None
    starts = [0, 16] if task == "math" else [0] if task == "update" else [96]
    with _bf16():
        state = model.commit(pages.view(1, -1))
        native, info = linked._read(model, state, 42, "learned")
        ref = dict(
            native=linked._score(model, native, 42, target, stale), pair=info["pages"], tokens=n
        )
        with patch.object(linked, "_predict", wraps=linked._predict) as gen:
            trials = s.predict(model, state, 42)
            assert gen.call_count == 4
            assert all(len(call.args) == 3 for call in gen.call_args_list)
            sample = s.measured(model, trials, 42, target, stale, cut, starts, ref)
            assert gen.call_count == 4
        assert w.checked(sample, cut, n, starts, task, ref) == 0
        for k in s.LOSSES:
            corrupt = deepcopy(sample)
            corrupt["native"][k] += 1.1e-7
            with pytest.raises(ValueError):
                w.checked(corrupt, cut, n, starts, task, ref)
        for k in ref["native"].keys() - set(s.LOSSES):
            corrupt = deepcopy(sample)
            corrupt["native"][k] ^= 1
            with pytest.raises(ValueError):
                w.checked(corrupt, cut, n, starts, task, ref)
        corrupt = deepcopy(sample)
        corrupt["recent"] = [0, 1]
        with pytest.raises(ValueError):
            w.checked(corrupt, cut, n, starts, task, ref)


def test_bad_pair_and_missing_arm_do_not_reach_scoring():
    with pytest.raises(ValueError):
        s.measured(None, {}, 0, [], None, 0, [], {})
    with pytest.raises(ValueError):
        s.measured(
            None,
            {k: (None, (2, 2), None) for k in s.ARMS},
            42,
            [1, 2, 3, 4],
            None,
            16352,
            [4096],
            {},
        )
