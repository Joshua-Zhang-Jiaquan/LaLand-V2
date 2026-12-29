"""No device queries. All tests run on synthetic CPU tensors."""

from pathlib import Path
import shutil
from statistics import NormalDist
import subprocess

import pytest
import torch

import architecture
from architecture import refinement
from confirmation_schedule import latent
from confirmation_schedule.plan import Schedule


def test_exact_installed_aten_words(tmp_path):
    cc = shutil.which("c++")
    assert cc is not None, "a C++ compiler is needed for the ATen reference"
    binary = tmp_path / "oracle"
    subprocess.run(
        [
            cc,
            "-std=c++17",
            "-O1",
            "-I",
            str(Path(torch.__file__).parent / "include"),
            str(Path(__file__).with_name("oracle.cpp")),
            "-o",
            str(binary),
        ],
        check=True,
    )
    requests = []
    for key in [0, latent.TRAINING_KEY, 2**64 - 1]:
        for row in [
            0,
            1,
            Schedule("confirmation", 42).row_key("latent", 16, 23),
            Schedule("transfer", 45).row_key("latent", 11778, 15),
            2**32 - 1,
        ]:
            for offset in [0, 1, 2**25 - 17, 2**32 - 17]:
                requests.append((key, row, offset, 17))
    observed = subprocess.run(
        [str(binary)],
        text=True,
        check=True,
        stdout=subprocess.PIPE,
        input="".join(" ".join(map(str, r)) + "\n" for r in requests),
    ).stdout.splitlines()
    for line, (key, row, offset, groups) in zip(observed, requests, strict=True):
        actual = latent.words([row], offset, groups, "cpu", key=key)
        assert actual.flatten().tolist() == [int(v) for v in line.split()]


def test_old_overlap_and_new_address_isolation():
    # Logical row 0 in update 1 and row 23 in update 16 shared a long _shifted_ prefix.
    original = (106, 1089)
    delta = ((original[1] - original[0]) * 0x1E35A7BD) & 0xFFFFFFFF
    assert delta == 464571
    block, skip = divmod(delta, 32 * 160)
    x = torch.empty(1, 2, 32, 160)
    a = refinement.gaussian(x, [original[0]], block).flatten()[skip : skip + 2048]
    b = refinement.gaussian(x, [original[1]], 0).flatten()[:2048]
    assert torch.equal(a, b)
    order = Schedule("confirmation", 42)
    u = latent.gaussian(x, [order.row_key("latent", 1, 0)], block).flatten()[skip : skip + 2048]
    v = latent.gaussian(x, [order.row_key("latent", 16, 23)], 0).flatten()[:2048]
    assert not torch.equal(u, v)


def test_moments_finiteness_and_coordinate_slices():
    order = Schedule("confirmation", 43)
    seeds = [order.row_key("latent", 1, i) for i in range(4)]
    x = torch.empty(4, 64, 32, 128, dtype=torch.bfloat16)
    before = torch.get_rng_state().clone()
    z = latent.gaussian(x, seeds, 7)
    assert torch.equal(before, torch.get_rng_state())
    assert z.dtype == torch.float32 and bool(torch.isfinite(z).all())
    assert abs(float(z.mean())) < 0.005
    assert abs(float(z.std()) - 1) < 0.005
    assert abs(float(z.pow(3).mean())) < 0.025
    assert abs(float(z.pow(4).mean()) - 3) < 0.04
    assert (torch.corrcoef(z.flatten(1)) - torch.eye(4)).abs().max() < 0.01
    chunks = [latent.gaussian(x[:, a:b], seeds, 7 + a) for a, b in ((0, 3), (3, 31), (31, 64))]
    assert torch.equal(z, torch.cat(chunks, dim=1))
    assert torch.equal(z.flip(0), latent.gaussian(x, list(reversed(seeds)), 7))
    assert torch.equal(z[2:], latent.gaussian(x[2:], seeds[2:], 7))
    words = latent.words([seeds[0]], 7 * 32 * 128 // 4, 8, "cpu")
    for i, value in enumerate(words[0].tolist()):
        p = ((value & 0xFFFFFF) + 0.5) / 2**24
        assert abs(NormalDist().inv_cdf(p) - float(z.flatten()[i])) < 2e-6


def test_last_offset_rejections_and_eval_untouched():
    x = torch.empty(1, 1, 32, 256)
    s = Schedule("transfer", 45)
    k = s.row_key("latent", 11778, 15)
    offset = 524288 // 32 - 1
    final = latent.gaussian(x, [k], offset)
    assert final.shape == x.shape and bool(torch.isfinite(final).all())
    before = refinement.gaussian(x, [42], 0)
    for keys, offset in [
        ([k], offset + 1),
        ([42], 0),
        ([s.row_key("corruption", 11778, 0)], 0),
        ([s.root("latent")], 0),
        ([s.row_key("latent", 8834, 0)], 498),
        ([k], -1),
    ]:
        with pytest.raises(ValueError):
            latent.gaussian(x, keys, offset)
    with pytest.raises(ValueError):
        latent.gaussian(x.expand(2, -1, -1, -1), [k, k], 0)
    assert torch.equal(refinement.gaussian(x, [42], 0), before)


@pytest.mark.parametrize("location", ["local", "persistent"])
@pytest.mark.parametrize("bf16", [False, True])
def test_training_only_backward_and_checkpoint_replay(monkeypatch, location, bf16):
    # Scoped to this test process. No training or evaluation source is rewritten.
    cfg = architecture.preset(
        "tiny",
        retrieval="indexed",
        supervision="none",
        refinement="diffusion",
        location=location,
        rounds=2,
        teacher_dim=16,
    )
    p = Schedule("confirmation", 44)
    torch.manual_seed(p.root("initialization"))
    m = architecture.build_model(cfg)
    original = {k: v.detach().clone() for k, v in m.state_dict().items()}
    x = torch.randint(cfg.text_vocab, (1, 256))
    a = torch.zeros_like(x, dtype=torch.bool)
    rows = (x, *architecture.corruption(x, a, p.row_key("corruption", 1, 3)))
    target = torch.randn(1, 256, 16, requires_grad=True)
    native = refinement.gaussian

    def run(segment, ck):
        m.zero_grad(set_to_none=True)
        with torch.autocast("cpu", enabled=bf16, dtype=torch.bfloat16, cache_enabled=False):
            result = m(
                *rows,
                seeds=[p.row_key("latent", 1, 3)],
                teacher=target,
                segment=segment,
                group=2,
                ck=ck,
            )
            loss = result[0].sum() / 256 + result[3].sum() * 0.01
        loss.backward()
        assert target.grad is None
        assert all(
            v.grad is not None and bool(torch.isfinite(v.grad).all())
            for v in m.parameters()
            if v.requires_grad
        )
        return (
            loss.detach(),
            *[v.grad.detach().clone() for v in m.parameters() if v.requires_grad],
        )

    with monkeypatch.context() as scoped:
        scoped.setattr(refinement, "gaussian", latent.gaussian)
        baseline = run(64, False)
        replay = run(64, True)
        for x1, x2 in zip(baseline, replay, strict=True):
            torch.testing.assert_close(x1, x2, rtol=0, atol=0)
        if not bf16:
            whole = run(256, False)
            for x1, x2 in zip(baseline, whole, strict=True):
                torch.testing.assert_close(x1, x2, rtol=1e-3, atol=1e-5)
    assert refinement.gaussian is native
    assert all(torch.equal(original[k], v) for k, v in m.state_dict().items())


def test_adamw_resume_from_saved_model_and_logical_cursor(monkeypatch, tmp_path):
    from confirmation_schedule.plan import receipt

    p = Schedule("confirmation", 42)
    torch.manual_seed(p.root("initialization"))
    cfg = architecture.preset(
        "tiny",
        retrieval="indexed",
        supervision="none",
        refinement="diffusion",
        location="persistent",
        rounds=2,
        teacher_dim=16,
    )
    model = architecture.build_model(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0003)
    tokens = torch.randint(cfg.text_vocab, (1, 128))
    answers = torch.zeros_like(tokens, dtype=torch.bool)
    teacher = torch.randn(1, 128, 16)

    def update(schedule, step):
        x = (
            tokens,
            *architecture.corruption(tokens, answers, schedule.row_key("corruption", step, 0)),
        )
        opt.zero_grad(set_to_none=True)
        loss, _, _, aux = model(
            *x,
            teacher=teacher,
            seeds=[schedule.row_key("latent", step, 0)],
            ck=True,
            segment=64,
            group=1,
        )
        score = loss.sum() / 128 + aux.sum() * 0.01
        score.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        return torch.cat(
            [
                score.detach().flatten(),
                *[
                    v.detach().flatten()
                    for w in model.parameters()
                    if w.requires_grad
                    for v in (w, w.grad, *opt.state[w].values())
                ],
            ]
        )

    with monkeypatch.context() as scope:
        scope.setattr(refinement, "gaussian", latent.gaussian)
        update(p, 1)
        checkpoint = tmp_path / "mini.pt"
        torch.save(
            dict(
                step=1, schedule=receipt(p), model=model.state_dict(), optimizer=opt.state_dict()
            ),
            checkpoint,
        )
        expected = update(p, 2)
        torch.manual_seed(17)
        torch.randn(512)
        resumed = torch.load(checkpoint, weights_only=True, map_location="cpu")
        spec = resumed["schedule"]
        q = Schedule(spec["phase"], spec["seed"])
        assert receipt(q) == spec
        model.load_state_dict(resumed["model"], strict=True)
        opt.load_state_dict(resumed["optimizer"])
        actual = update(q, resumed["step"] + 1)
        assert torch.equal(expected, actual)
