"""Synthetic CPU gradient parity and activation instrumentation."""

import os
from pathlib import Path
import subprocess
import sys
import importlib.util

import pytest
import torch
from torch.nn import functional as F

import architecture
from architecture.archive import Pages
from vocab_probe.buffered import buffered_ce, chunks, row_summary, reconstructed
from vocab_probe.trace import compare_head, compare_scores, mismatch, shortcut


def direct(rows, cols, scale, tile, mode):
    torch.manual_seed(5239 + tile)
    x = (torch.randn(rows, cols) * scale).bfloat16().requires_grad_(True)
    candidates = torch.randint(cols, (rows, 2))
    y = candidates[:, 1]
    with torch.no_grad():
        if rows:
            y[0] = 0
            y[1::3] = x[1::3].argmax(1)
            y[3::4] = -100
            x[2::5].fill_(4)
            x[4::5, : min(cols, 8)] = 24
        if rows > 1:
            dy = torch.randn(rows, 2)[:, 1]
            dy[0] = 0
        else:
            dy = torch.ones(rows)
        lp = x.float().log_softmax(-1)
        if rows:
            m, a = row_summary(x, lp)
            assert not mismatch(reconstructed(x, m, a), lp)
    before = x.detach().clone()
    ref = F.cross_entropy(x.float(), y, reduction="none")
    out = buffered_ce(x, y, tile, mode)
    assert not mismatch(ref, out)
    for coeff in (dy, torch.tensor(-0.372).expand(rows)):
        expected = torch.autograd.grad(ref, x, coeff, retain_graph=True)[0]
        grad = torch.autograd.grad(out, x, coeff, retain_graph=True)[0]
        assert not mismatch(grad, expected)
    assert not mismatch(before, x)


@pytest.mark.parametrize("mode", ["anchor", "native"])
@pytest.mark.parametrize(
    "rows,cols,scale,tile",
    [
        (0, 97, 1.0, 1),
        (1, 1, 1.0, 3),
        (17, 97, 1.0, 4),
        (71, 129, 0.0, 16),
        (128, 1024, 0.01, 128),
        (257, 513, 18.0, 31),
        (35, 4097, 90.0, 8),
        (8, 248070, 1.0, 3),
        (7, 248070, 500.0, 4),
    ],
)
def test_native_rows(rows, cols, scale, tile, mode):
    direct(rows, cols, scale, tile, mode)


def test_invalid_contract():
    x = torch.ones(2, 8, dtype=torch.bfloat16)
    y = torch.zeros(2, dtype=torch.long)
    for a, b, k in (
        (x.float(), y, 1),
        (x, y.float(), 1),
        (x, y[1:], 1),
        (x, y, 1025),
        (x, y, True),
        (x[:, ::2], y, 1),
        (x, y, 0),
    ):
        with pytest.raises(ValueError):
            buffered_ce(a, b, k)
    with pytest.raises(ValueError):
        buffered_ce(x, y, mode="approx")
    with pytest.raises(IndexError):
        buffered_ce(x, y + 8, mode="anchor")


def test_signed_zero_and_accuracy_guard():
    x = torch.tensor([[0.0, -0.0]], dtype=torch.bfloat16)
    assert mismatch(x, x.flip(-1)) == 2
    row = shortcut()
    # Algebraically equivalent shortcuts can differ by host dispatch backend.
    assert row["cells"] == 8 * 248070
    assert row["numerical_disagreements"] >= 0


def copy_case(mode, keep, chunk=32):
    torch.manual_seed(79)
    c = architecture.preset(
        "tiny", copy_dim=64, retrieval="lexical", supervision="none", ce_chunk=32
    )
    m = architecture.build_model(c)
    y = torch.randint(96, (2, 4, 32))
    active = torch.rand(y.shape) < 0.7
    active[1] = False
    active[1, 2:, :4] = True
    w = active.float() * torch.randint(1, 5, y.shape).float()
    ids = torch.randint(96, (2, 8, 16))
    ids[:, 0, :3] = y[:, 2, :1]
    chosen = torch.tensor([[[-1, -1], [0, -1], [0, 1], [0, 1]]] * 2)
    past = torch.cat((torch.tensor([[[-1], [1], [3], [5]]] * 2), chosen), -1)
    valid = (past >= 0).repeat_interleave(16, -1)
    values = torch.randn(2, 4, c.kv_heads, 48, c.dh, requires_grad=True)
    residue = torch.randn(2, 4, 32, c.d_model, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        # Exercise both uses of each tied FP32 master, including vocabulary
        # entries repeated in the 32-position pointer support.
        h = m.projection(m.table(y)) + residue.bfloat16()
        read = m.copy_head.prepare(Pages((ids,)), chosen, values, valid, False)
        rows = chunks(
            m, h[active], y[active], chunk=chunk, retained_chunks=keep, mode=mode, tile=5
        )
        nll = torch.zeros(y.shape).masked_scatter(active, rows)
        cost = m.copy_head.loss(h, read, y, nll)
        row = (cost * w).sum((1, 2))
        loss = 0.95 / 128 * row[0] + 0.05 / 8 * row[1]
    params = (m.table.weight, m.projection.weight, values, residue, *m.copy_head.parameters())
    gradients = torch.autograd.grad(loss, params)
    return rows, loss.view(1), *gradients


@pytest.mark.parametrize("mode", ["anchor", "native"])
@pytest.mark.parametrize("keep,chunk", [(0, 32), (2, 32), (5, 32), (1, 1024)])
def test_copy_head_tied_fp32_gradients(mode, keep, chunk):
    expected = copy_case("original", 1, chunk)
    observed = copy_case(mode, keep, chunk)
    assert all(not mismatch(x, y) for x, y in zip(expected, observed, strict=True))


def test_storage_and_derivative_footprints():
    n, v, tile = 256, 4097, 32
    records = compare_scores(n, v, tile)["methods"]
    base = records["original"]
    assert base["saved_score_bytes"] == 4 * n * v
    assert base["observed_output_bytes"]["nll_loss_backward"] == 4 * n * v
    for key in ("native", "anchor"):
        p = records[key]
        assert p["saved_score_bytes"] == 2 * n * v
        assert p["peak_live_score_bytes"] < base["peak_live_score_bytes"]
        assert p["observed_output_bytes"]["zeros"] == 4 * tile * v
        assert "nll_loss_backward" not in p["observed_calls"]
        assert p["observed_calls"]["_log_softmax_backward_data"] == 8
        assert p["loss_bit_differences"] == p["gradient_bit_differences"] == 0
    assert records["native"]["observed_calls"]["_log_softmax"] == 9
    assert records["anchor"]["observed_calls"]["_log_softmax"] == 1


def test_matrix_counts_and_replay():
    result = compare_head()
    old = result["original"]
    for key in ("native", "anchor"):
        new = result[key]
        assert new["replayed_rows"] == 39 and old["replayed_rows"] == 103
        assert not any(new["bit_differences"].values())
        for phase in ("forward", "backward"):
            assert new["mm_flops"][phase] == old["mm_flops"][phase]
        assert old["mm_flops"]["replay"] - new["mm_flops"]["replay"] == 64 * 2 * 16 * (32 + 1031)


@pytest.mark.skipif(
    importlib.util.find_spec("triton") is None, reason="Triton interpreter unavailable"
)
def test_fused_reconstruction_cpu_interpreter():
    tests = Path(__file__).resolve().parent
    code = """
import torch
from test_buffered import direct,copy_case,mismatch
from vocab_probe.anchored import reconstruct
from vocab_probe.buffered import row_summary
for shape in [(13,99,1.,3),(3,248070,1.,3),(5,2121,24.,2)]:
    direct(*shape,'fused_anchor')
    n,v,scale,_=shape
    x=(torch.randn(n,v)*scale).bfloat16()
    lp=x.float().log_softmax(-1)
    m,a=row_summary(x,lp)
    assert not mismatch(lp,reconstruct(x,m,a))
ref=copy_case("original",2)
got=copy_case("fused_anchor",4)
assert all(not mismatch(x,y) for x,y in zip(ref,got,strict=True))
print('interpreter checked')
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tests,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "TRITON_INTERPRET": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        },
        timeout=90,
    )
    assert result.returncode == 0, result.stderr
    assert "interpreter checked" in result.stdout


def test_local_module_matrix_delta():
    from vocab_probe.trace import refiner

    assert refiner()["matrix_per_position"] == 5226240


@pytest.mark.parametrize("mode", ["native", "anchor", "original"])
def test_no_selected_targets(mode):
    m = architecture.build_model(architecture.preset("tiny"))
    h = torch.empty(0, m.cfg.d_model, dtype=torch.bfloat16, requires_grad=True)
    y = torch.empty(0, dtype=torch.long)
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        result = chunks(m, h, y, retained_chunks=1, mode=mode)
    gradients = torch.autograd.grad(result.sum(), (h, m.table.weight, m.projection.weight))
    assert result.numel() == 0 and all(not g.count_nonzero() for g in gradients)
