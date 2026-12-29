"""Model-level checks. All tokens and teacher weights are synthetic."""

from dataclasses import asdict
from unittest.mock import patch

import pytest
import torch

import architecture as a
from architecture import routing
import model as block


def batch(c, b=2, n=256, seed=721):
    rng = torch.Generator().manual_seed(seed)
    ids = torch.randint(c.text_vocab, (b, n), generator=rng)
    answers = torch.zeros_like(ids, dtype=torch.bool)
    answers[0, -4:] = True
    ev = torch.full((b, n // 32, 2), -1, dtype=torch.long)
    ev[0, -1] = torch.tensor([1, 3])
    return (ids, *a.corruption(ids, answers, seed, decoder=c.decoder)), ev


def assert_dense_gradients(model):
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, name
            assert p.grad.isfinite().all(), name


def test_strict_legacy_packed_parity():
    torch.manual_seed(451)
    old = block.LaLaLanD(block.tiny(True))
    net = a.build_model(asdict(a.preset("tiny")))
    net.load_state_dict(old.state_dict(), strict=True)
    rows, _ = batch(net.cfg)
    policy = (1, 64, 0)
    legacy = old(*rows, policy=policy)
    result = net(*rows, policy=policy)
    for x, y in zip(legacy, result[:3], strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    for model, values in ((old, legacy), (net, result)):
        (values[0].mean() + values[1].mean()).backward()
        assert_dense_gradients(model)
    for x, y in zip(old.parameters(), net.parameters(), strict=True):
        torch.testing.assert_close(x.grad, y.grad, rtol=0, atol=0)
    ids = rows[0]
    first = old.predict(old.commit(ids), generate=False)
    second = net.predict(net.commit(ids), generate=False)
    for i in (0, 2, 3):
        torch.testing.assert_close(first[i], second[i], atol=2e-6, rtol=1e-6)


@pytest.mark.parametrize(
    "options",
    [
        dict(
            memory="gated",
            retrieval="indexed",
            supervision="both",
            refinement="deterministic",
            rounds=2,
            location="persistent",
        ),
        dict(
            memory="write",
            retrieval="exhaustive",
            supervision="evidence",
            refinement="diffusion",
            location="persistent",
            rounds=2,
            decoder="ar",
            hierarchy=False,
        ),
        dict(
            memory="forget",
            correction="evicted",
            resident_pages=5,
            supervision="gain",
            decoder="ar",
            refinement="deterministic",
            rounds=2,
            tied=False,
        ),
        dict(
            retrieval="none",
            memory="gated",
            hierarchy=False,
            refinement="diffusion",
            rounds=2,
            tied=False,
        ),
        dict(retrieval="recent", correction="subtract", decoder="ar"),
        dict(retrieval="indexed", memory="gated", supervision="evidence", correction="uncorrected"),
    ],
)
def test_streamed_replay_and_gradients(options):
    torch.manual_seed(249)
    c = a.preset("tiny", **options)
    x, ev = batch(c)
    teacher = None
    if c.refinement == "diffusion":
        teacher = a.extract_teacher(block.LaLaLanD(block.tiny()).eval(), x[0])
    m = a.build_model(c)
    reference = None
    for ck in (False, True):
        m.zero_grad(set_to_none=True)
        result = m(
            *x,
            segment=64 if ck else 256,
            group=2,
            ck=ck,
            evidence=ev,
            teacher=teacher,
            seeds=[44, 68],
        )
        (result[0].mean() / 256 + 0.05 * result[1].mean() + 0.01 * result[3].mean()).backward()
        assert_dense_gradients(m)
        values = [*result, *[p.grad.detach().clone() for p in m.parameters() if p.requires_grad]]
        if reference is None:
            reference = [v.detach().clone() for v in values]
        else:
            for u, v in zip(reference, values, strict=True):
                torch.testing.assert_close(u, v, rtol=5e-4, atol=3e-6)


@pytest.mark.parametrize("decoder", ["ar", "diffusion"])
@pytest.mark.parametrize("hierarchy", [False, True])
@pytest.mark.parametrize("refinement", ["none", "deterministic"])
@torch.no_grad()
def test_hierarchy_decoder_state_factorial_prefix_isolation(decoder, hierarchy, refinement):
    torch.manual_seed(532)
    c = a.preset(
        "tiny",
        decoder=decoder,
        hierarchy=hierarchy,
        refinement=refinement,
        memory="gated",
        retrieval="indexed",
        rounds=1 if refinement == "none" else 2,
    )
    m = a.build_model(c).eval()
    ids = batch(c)[0][0]
    # Vary every target and every subsequent block. Teacher forcing cannot leak
    # through the encoder, hidden loop, sparse selection or the AR residual.
    slot = 9
    anchor = 5
    changed = ids.clone()
    boundary = anchor * 32 + slot
    changed[:, boundary:] = (changed[:, boundary:] + 43) % c.text_vocab

    def run(tokens):
        x = tokens.reshape(len(tokens), -1, 32)
        rot = m.rotation(x)
        plan, bank, chosen, _, _ = m.prepare(x, rot, False, False)
        y = x.clone()
        if c.decoder == "diffusion":
            y[:, :, slot:] = c.mask_id
        h = m.denoise(y, x.new_full(x.shape[:2], 3), rot, plan, bank)[0]
        return (
            m.logits(h[:, anchor, slot]),
            plan[:, : anchor + 1],
            chosen[:, : anchor + 1],
            bank[0][:, : anchor + 1],
        )

    result = run(ids)
    for left, right in zip(result, run(changed), strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    state = m.commit(ids[:, : 32 * anchor])
    first, _, pages, _ = m.predict(state, generate=False, prefix=ids[:, 32 * anchor : boundary])
    torch.testing.assert_close(first, result[0], rtol=1e-4, atol=2e-6)
    assert torch.equal(pages, result[2][:, anchor])


def test_injected_training_positives_never_force_a_read():
    torch.manual_seed(114)
    c = a.preset("tiny", retrieval="indexed", supervision="evidence")
    m = a.build_model(c)
    rows, evidence = batch(c, n=768)
    ids = rows[0]
    x = ids.view(2, -1, 32)
    diagnostics = {}
    m.prepare(x, m.rotation(x), diagnostics=diagnostics)
    negative = diagnostics["candidates"][0, -1].tolist()
    missing = next(i for i in range(44) if i not in negative)
    evidence[0, -1] = torch.tensor([missing, -1])
    deployed = m(*rows, ck=False)
    trained = m(*rows, ck=False, evidence=evidence)
    torch.testing.assert_close(deployed[0], trained[0], rtol=0, atol=0)
    assert trained[1][0] > 0 and trained[1][1] == 0 and deployed[1].sum() == 0
    trained[1].sum().backward()
    assert m.router.k.weight.grad.abs().sum() > 0
    assert m.router.q.weight.grad.abs().sum() > 0
    m.zero_grad(set_to_none=True)
    (deployed[0].sum() + deployed[1].sum()).backward()
    assert_dense_gradients(m)


def test_teacher_loss_only_and_seed_stability():
    torch.manual_seed(911)
    c = a.preset(
        "tiny",
        retrieval="indexed",
        refinement="diffusion",
        location="persistent",
        rounds=2,
        teacher_dim=24,
    )
    m = a.build_model(c)
    rows, _ = batch(c, n=192)
    teacher = torch.randn(2, 192, 24, requires_grad=True)
    with pytest.raises(ValueError, match="requires a frozen teacher"):
        m(*rows, ck=False)
    first = m(*rows, teacher=teacher, seeds=[61, 83], ck=False)
    second = m(*rows, teacher=-teacher, seeds=torch.tensor([[61], [83]]), ck=False)
    for left, right in zip(first[:3], second[:3], strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert not torch.equal(first[-1], second[-1])
    first[-1].mean().backward()
    assert teacher.grad is None
    assert m.refiner.cells[0].down.weight.grad.abs().sum() > 0
    sub = m(*(z[1:] for z in rows), teacher=teacher[1:], seeds=83, ck=False)
    torch.testing.assert_close(first[0][1], sub[0][0])
    torch.testing.assert_close(first[-1][1], sub[-1][0])


@pytest.mark.parametrize(
    "options",
    [
        dict(retrieval="indexed", refinement="diffusion", location="persistent", rounds=4),
        dict(
            retrieval="exhaustive",
            refinement="deterministic",
            location="persistent",
            rounds=2,
            correction="evicted",
            resident_pages=7,
            decoder="ar",
        ),
        dict(retrieval="indexed", archive="host", refinement="deterministic", rounds=2),
    ],
)
@torch.no_grad()
def test_one_selection_and_write_including_reveal_loop(options):
    torch.manual_seed(291)
    m = a.build_model(a.preset("tiny", memory="gated", **options)).eval()
    ids = batch(m.cfg, n=160)[0][0]
    seed = [11, 12]
    state = m.commit(ids, seeds=seed)
    prefix = ids[:, : 25 if m.cfg.decoder == "ar" else 3]
    with (
        patch.object(routing, "select", wraps=routing.select) as select,
        patch.object(m, "_pages", wraps=m._pages) as writes,
    ):
        first, full, pages, mass, next_state = m.predict(
            state, seed=seed, prefix=prefix, return_state=True
        )
    assert select.call_count == writes.call_count == 1
    assert torch.equal(full[:, : prefix.size(1)], prefix)
    assert (full >= 0).all() and (full < m.cfg.text_vocab).all()
    assert torch.isfinite(first).all() and torch.isfinite(mass)
    assert state.keys.size(1) == 10 and next_state.keys.size(1) == 12
    reference = m.commit(torch.cat((ids, full), 1), seeds=seed)
    for x, y in [(next_state.full, reference.full), (next_state.prior, reference.prior)]:
        torch.testing.assert_close(x, y, rtol=5e-5, atol=5e-5)
    if m.cfg.location == "persistent":
        torch.testing.assert_close(next_state.latent, reference.latent, rtol=5e-5, atol=5e-5)
    if m.cfg.retrieval == "indexed":
        assert torch.equal(next_state.index, reference.index)
    if m.cfg.correction == "evicted":
        assert sum(z.size(1) for z in next_state.keys.chunks) <= m.cfg.resident_pages


@torch.no_grad()
def test_diagnostics_modify_only_requested_part():
    torch.manual_seed(71)
    m = a.build_model(a.preset("tiny", memory="gated", retrieval="indexed")).eval()
    ids = batch(m.cfg, n=256)[0][0]
    state = m.commit(ids)
    block_ids = ids[:, :32].view(2, 1, 32)
    rot = m.rotation(block_ids, 256)
    force = torch.tensor([[[1, 3]], [[4, 5]]])

    def bank(**opts):
        diag = {"force": force, **opts}
        result = m.prepare(block_ids, rot, False, False, state, diagnostics=diag)
        assert torch.equal(result[2], diag["selected"])
        return result[1]

    exact = bank()
    shuffled = bank(shuffle=True)
    for i in [0, 1, 3, 4]:
        assert torch.equal(exact[i], shuffled[i])
    assert not torch.equal(exact[2], shuffled[2])
    disabled = bank(no_sparse=True)
    assert not disabled[3].any()
    assert torch.equal(disabled[0], state.full)
    assert not bank(no_linear=True)[0].any()
    for invalid in ([1, 1], [15, -1], [16, -1], [-3, 1]):
        with pytest.raises(ValueError):
            bank(force=torch.tensor([[invalid], [invalid]]))


def test_parameter_and_configuration_limits():
    with torch.device("meta"):
        for size, expected in (("200m", 199635840), ("1b", 1011708416)):
            baseline = a.build_model(a.preset(size))
            assert sum(baseline.owners().values()) == expected
            for h in (True, False):
                cfg = a.preset(
                    size,
                    memory="gated",
                    hierarchy=h,
                    retrieval="indexed",
                    refinement="diffusion",
                    location="persistent",
                    rounds=4,
                    tied=False,
                    decoder="ar",
                )
                m = a.build_model(cfg)
                assert (m.owners()["H"] > 0) == h
                assert abs(sum(m.owners().values()) / expected - 1) < 0.02
    with pytest.raises(ValueError):
        a.preset("tiny", memory="write", correction="subtract")
    with pytest.raises(ValueError):
        a.preset("tiny", retrieval="indexed", correction="evicted")
