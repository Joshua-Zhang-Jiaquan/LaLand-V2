"""Compare every bit and verify that preparation never modifies training state."""

import gc
import json
from pathlib import Path
import weakref

import pytest
import torch
from torch import nn

from architecture import build_model, preset
from evaluation import inference
from prepared_inference import audit, prepared
from prepared_inference.audit import same


def bf16():
    return torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False)


def model(**kw):
    torch.manual_seed(854)
    return build_model(preset("tiny", **kw)).eval()


def test_receipt_matches_frozen_cpu_sources():
    expected = Path(audit.__file__).with_name("receipt.json").read_text()
    assert json.dumps(audit.receipt(), sort_keys=True, indent=2) + "\n" == expected


@pytest.mark.parametrize(
    "decoder,route,copy,dual",
    [
        ("diffusion", "lexical", 64, True),
        ("ar", "indexed", 64, True),
        ("diffusion", "exhaustive", 0, False),
        ("ar", "lexical", 0, False),
    ],
)
def test_partial_prompts_seeded_greedy_stochastic_qa_and_likelihood(decoder, route, copy, dual):
    m = model(
        decoder=decoder,
        retrieval=route,
        supervision="none",
        memory="gated",
        copy_dim=copy,
        hierarchy=dual,
        refinement="diffusion",
        rounds=2,
        location="persistent",
    )
    seeds = (5, 2**32 - 1)
    p = torch.randint(0, 91, (2, 109))
    answer = torch.randint(0, 91, (2, 34))
    with torch.inference_mode(), bf16(), prepared(m) as rep:
        before = torch.get_rng_state()
        ctx = inference.prefill(m, p, seeds)
        alt = inference.prefill(rep, p, seeds)
        same(ctx.state, alt.state)
        for k in (0, 1, 13, 31):
            cut = answer[:, :k]
            for greedy in (False, True):
                args = dict(greedy=greedy, seed=seeds, prefix=cut, return_state=True)
                a, b = {}, {}
                x = m.predict(ctx.state, diagnostics=a, **args)
                y = rep.predict(alt.state, diagnostics=b, **args)
                same(x, y)
                same(a, b)
                assert y[-1].keys.size(1) == ctx.state.keys.size(1) + 2
                assert torch.equal(y[1][:, :k], cut)
        same(inference.generate(m, ctx, 47), inference.generate(rep, alt, 47))
        same(
            inference.continuation_nll(m, ctx, answer), inference.continuation_nll(rep, alt, answer)
        )
        options = [answer[:, :3], answer[:, 1:5]]
        same(inference.choose(m, ctx, options, "mean"), inference.choose(rep, alt, options, "mean"))
        same(before, torch.get_rng_state())


@pytest.mark.parametrize("dec", ["ar", "diffusion"])
def test_multicut_prefill_and_native_resumption(dec):
    m = model(
        retrieval="lexical",
        supervision="none",
        memory="gated",
        decoder=dec,
        copy_dim=64,
        location="persistent",
        refinement="deterministic",
        rounds=2,
    )
    p = torch.randint(0, 96, (1, 4131))
    with torch.inference_mode(), bf16():
        baseline = inference.prefill(m, p)
        with prepared(m) as rep:
            fitted = inference.prefill(rep, p)
            same(baseline.state, fitted.state)
            same(baseline.prefix, fitted.prefix)
            same(inference.read(m, baseline, True), inference.read(rep, fitted, True))
            # Adopt a native prefill for one request and return its carry to the native model.
            y = rep.predict(baseline.state, seed=241, prefix=baseline.prefix, return_state=True)
        x = m.predict(baseline.state, seed=241, prefix=baseline.prefix, return_state=True)
        same(x, y)
        same(m.commit(p[:, :64], x[-1]), m.commit(p[:, :64], y[-1]))


@pytest.mark.parametrize("decoder", ["ar", "diffusion"])
def test_streaming_partial_bank_and_copy_interventions(decoder):
    m = model(decoder=decoder, retrieval="indexed", copy_dim=64, memory="write")
    p = torch.randint(0, 96, (1, 128))
    with torch.inference_mode(), bf16(), prepared(m) as rep:
        state = m.commit(p)
        y = p[:, :32].reshape(1, 1, 32).clone()
        y[:, :, 11:] = m.cfg.mask_id

        def score(net, carry):
            rot = net.rotation(y, p.size(1))
            plan, bank, pages, _, _ = net.prepare(
                y, rot, False, False, carry, seeds=17, read_only=True
            )
            h, _, mass = net.denoise(
                y, y.new_full((1, 1), 1 if decoder == "ar" else 3), rot, plan, bank
            )
            return (
                plan,
                bank,
                pages,
                mass,
                net.score_slots(h, bank, 11),
                net.score_slots(h, bank, 11, copy=False),
            )

        same(score(m, state), score(rep, state))
        for diag in (
            dict(no_copy=True),
            dict(shuffle=True),
            dict(no_sparse=True),
            dict(no_linear=True),
        ):
            args = dict(seed=599, prefix=p[:, :11], return_state=True)
            same(
                m.predict(state, diagnostics=diag.copy(), **args),
                rep.predict(state, diagnostics=diag.copy(), **args),
            )


def test_real_identity_ties_zero_logit_ties_and_deterministic_rng():
    m = model(decoder="ar", retrieval="indexed")
    m.body[0].out.weight = m.encoder[0].out.weight
    with torch.no_grad():
        m.table.weight.zero_()
    with torch.inference_mode(), bf16(), prepared(m) as rep:
        shadow = rep._replica
        assert shadow.body[0].out.weight is shadow.encoder[0].out.weight
        assert shadow.projection.weight.data_ptr() == shadow.projection.weight.T.data_ptr()
        assert shadow.table.weight[: m.cfg.text_vocab].data_ptr() == shadow.table.weight.data_ptr()
        assert shadow.table.weight.dtype == shadow.projection.weight.dtype == torch.bfloat16
        assert shadow.time.weight.dtype == shadow.final.weight.dtype == torch.float32
        assert shadow.table.weight.data_ptr() != m.table.weight.data_ptr()
        for greedy in (True, False):
            args = dict(seed=(1337,), greedy=greedy, return_state=True)
            x = m.predict(None, **args)
            y = rep.predict(None, **args)
            same(x, y)
            if greedy:
                assert not torch.count_nonzero(y[1])


def test_unsafe_aliases_are_rejected():
    a = model()
    a.body[0].out.weight = nn.Parameter(a.encoder[0].out.weight.detach())
    b = model()
    b.time.weight = b.table.weight
    with torch.inference_mode(), bf16():
        for m in (a, b):
            with pytest.raises(ValueError), prepared(m):
                pass


@pytest.mark.parametrize(
    "action", ["table", "projection", "body", "buffer", "reload", "replace", "train"]
)
def test_invalidate_on_source_changes(action):
    m = model(retrieval="indexed")
    with torch.inference_mode(), bf16(), prepared(m) as rep:
        if action == "table":
            m.table.weight[0].add_(1)
        elif action == "projection":
            m.projection.weight[0].add_(1)
        elif action == "body":
            m.body[0].qkv.weight.mul_(2)
        elif action == "buffer":
            m.hash_planes.zero_()
        elif action == "reload":
            m.load_state_dict(m.state_dict())
        elif action == "replace":
            m.body[0].qkv.weight = nn.Parameter(m.body[0].qkv.weight.clone())
        else:
            m.body[0].train()
        with pytest.raises(RuntimeError):
            rep.predict(None)
        m.eval()
        with pytest.raises(RuntimeError):
            rep.logits(torch.ones(1, 32))


def test_no_autocast_no_grad_training_hooks_or_replay_escape():
    m = model()
    with pytest.raises(RuntimeError), prepared(m):
        pass
    with torch.no_grad(), bf16(), pytest.raises(RuntimeError), prepared(m):
        pass
    with (
        torch.inference_mode(),
        torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=True),
        pytest.raises(RuntimeError),
        prepared(m),
    ):
        pass
    with torch.inference_mode(), bf16():
        with pytest.raises(RuntimeError), prepared(m.train()):
            pass
        m.eval()
        with pytest.raises(RuntimeError), prepared(model()):
            pass
        hook = m.register_forward_hook(lambda *args: None)
        with pytest.raises(RuntimeError), prepared(m):
            pass
        hook.remove()
        with prepared(m) as rep:
            assert not hasattr(rep, "parameters") and not hasattr(rep, "state_dict")
            assert not hasattr(rep, "train") and not callable(rep)
            with torch.autocast("cpu", enabled=False), pytest.raises(RuntimeError):
                rep.predict(None)
            with pytest.raises(ValueError):
                rep.prepare(None, None, training_labels=True)
            with pytest.raises(ValueError):
                rep.prepare(None, None, ck=True)
        with pytest.raises(RuntimeError):
            rep.predict(None)


def training_step(m, words):
    x = words.reshape(1, -1, 32)
    mask = x % 3 == 0
    weight = mask.float()
    outputs = m.train()(
        words, mask, torch.ones_like(mask[:, :, 0], dtype=torch.long), weight, segment=64, ck=False
    )
    objective = outputs[0].sum()
    assert torch.isfinite(objective).all()
    objective.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    return outputs, [None if p.grad is None else p.grad.clone() for p in m.parameters()]


def test_no_source_mutation_and_bitwise_next_training_gradients_after_failure():
    m = model(decoder="diffusion", memory="gated", retrieval="indexed", copy_dim=64)
    control = model(decoder="diffusion", memory="gated", retrieval="indexed", copy_dim=64)
    words = torch.randint(0, 96, (1, 128))
    before = [(p.data_ptr(), p._version, p.requires_grad) for p in m.parameters()]
    with torch.inference_mode(), bf16(), pytest.raises(ValueError):
        with prepared(m) as rep:
            held = weakref.ref(rep._replica.table.weight)
            rep.commit(words)
            rep.predict(None, prefix=words)
    gc.collect()
    assert held() is None
    assert before == [(p.data_ptr(), p._version, p.requires_grad) for p in m.parameters()]
    same(m.state_dict(), control.state_dict())
    same(training_step(m, words), training_step(control, words))


def test_frozen_source_fp32_remainder_and_lifetime():
    m = model(
        retrieval="indexed",
        memory="gated",
        refinement="diffusion",
        rounds=2,
        location="persistent",
        copy_dim=64,
    ).requires_grad_(False)
    data = torch.randint(0, 96, (2, 64))
    with torch.inference_mode(), bf16():
        with prepared(m) as r:
            replica = r._replica
            assert all(not v.requires_grad for v in replica.parameters())
            assert replica.copy_head.gate.weight.dtype == torch.bfloat16
            assert replica.copy_head.gate_slot.dtype == torch.float32
            assert replica.gates.forget.weight.dtype == torch.bfloat16
            assert replica.refiner.target_basis.dtype == torch.float32
            assert replica.hash_planes.dtype == torch.float32
            # Exposed BOS values are copies. The immutable read equations use the private source.
            r.bos.fill_(0)
            a = m.commit(data, seeds=(5, 8))
            b = r.commit(data, seeds=(5, 8))
            same(a, b)
            same(
                m.predict(a, seed=(7, 9), return_state=True),
                r.predict(b, seed=(7, 9), return_state=True),
            )
        with pytest.raises(RuntimeError):
            r.commit(data)


def test_unusable_source_layout_and_missing_context():
    ordinary = model()
    bad = model().to(torch.bfloat16)
    with torch.inference_mode(), bf16():
        with pytest.raises(RuntimeError), prepared(bad):
            pass
        with pytest.raises(TypeError), prepared(nn.Linear(1, 1)):
            pass
        with prepared(ordinary) as r:
            with torch.inference_mode(False), pytest.raises(RuntimeError):
                r.commit(torch.ones(1, 32, dtype=torch.long))


def test_eager_output_only_setup_is_charged_even_for_a_prefill():
    cfg = audit.extrapolation("200m", "diffusion")["scenarios"]["prefill_4096"]
    assert (
        cfg["output_only_cast_bytes"]
        == cfg["native_cast_bytes"] + cfg["output_only_extra_storage_bytes"]
    )
    m = model(retrieval="indexed")
    ids = torch.zeros((1, 64), dtype=torch.long)
    with torch.inference_mode(), bf16():
        with audit.Casts(m) as plain:
            m.commit(ids)
        with audit.Casts(m) as cached:
            audit.reuse.ProjectionCache(m).commit(ids)
    diff = cached.stats["weight_cast_values"] - plain.stats["weight_cast_values"]
    assert diff == m.cfg.embed_width * (m.cfg.text_vocab + m.cfg.d_model)
