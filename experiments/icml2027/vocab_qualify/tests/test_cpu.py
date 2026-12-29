"""Only small generated tensors. No CUDA device or model checkpoint is opened."""

import pytest
import torch
from vocab_qualify import protocol as p
from vocab_qualify import trial


@pytest.mark.parametrize("mode", ("native", "anchor"))
def test_exact_miniature_tied_and_replayed_paths(mode):
    report = trial.cpu_smoke(mode)
    assert report["cases"] == 10 and report["cpu_equal"] and not report["h100_qualified"]
    device = torch.device("cpu")
    for rank, n in enumerate(p.ROWS):
        scores = trial.Scores(rank, n, device, 97)
        assert trial.safety(scores, mode, 0, 0)["counts"] == {"loss": n, "bf16_score_grad": 97 * n}


def test_exact_integer_views_reject_signed_zero_and_nonfinite():
    for dtype in (torch.bfloat16, torch.float32):
        base = dict(loss=(torch.tensor([0.0], dtype=dtype),))
        for value, reason in (
            (-0.0, "candidate_drift"),
            (float("inf"), "nonfinite"),
            (float("nan"), "nonfinite"),
        ):
            with pytest.raises(trial.Rejected, match=reason):
                trial.compare(
                    base, dict(loss=(torch.tensor([value], dtype=dtype),)), "candidate_drift"
                )


def test_native_repeat_drift_blocks_all_candidates():
    class Drift:
        calls = 0

        def run(self, mode, tile, keep):
            assert mode == "original"
            self.calls += 1
            return dict(loss=(torch.tensor([float(self.calls)]),))

    w = Drift()
    with pytest.raises(trial.Rejected, match="native_drift"):
        trial.safety(w, "native", 1, 1)
    assert w.calls == 2


def test_pointer_coverage_and_metadata_only_full_shapes():
    model = trial.make_head(torch.device("meta"))
    shape = p.counts(("head", 31, 1, 1), 0)
    assert model.table.weight.is_meta
    assert shape["copy"] == sum(x.numel() for x in model.copy_head.parameters())
    assert shape["projection"] == model.projection.weight.numel()
    assert shape["table"] == model.table.weight.numel()
    device = torch.device("cpu")
    small = trial.make_head(device, small=True)
    for rank in range(8):
        work = trial.Work(small, rank, 129, device)
        assert min(work.support) > 0 and sum(work.support) == 129
        got = trial.safety(work, "anchor", 1, 2, tiles=(7, 16, 17))
        assert got["pointer"] == p.pointer_counts(129, rank)
        assert small.native_calls == [6, 130]
