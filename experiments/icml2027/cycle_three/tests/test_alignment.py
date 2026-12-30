"""Independent references for aligned pointer logits, shifted copies and causal isolation."""

from dataclasses import asdict
from unittest.mock import patch

import pytest
import torch

import architecture
from architecture import lexical
from cycle_three.alignment import matches
from cycle_three.model import ARMS, Config, Model, preset
from cycle_two.model import Model as Previous
from cycle_two.model import preset as previous_preset
from iterative.local import archive_bytes


def make(arm="F2", alignment=True):
    torch.manual_seed(751)
    return Model(preset(arm, "tiny", alignment=alignment))


def test_matches_against_scalar_with_competing_runs_and_missing_page():
    torch.manual_seed(193)
    recent = torch.randint(5, (2, 3, 16))
    current = torch.randint(5, (2, 3, 32))
    pages = torch.randint(5, (2, 3, 32))
    pages[0, 0, :16] = recent[0, 0]
    pages[1, 2, 16:] = torch.cat((recent[1, 2, -7:], current[1, 2, :9]))
    valid = torch.ones_like(pages, dtype=torch.bool)
    valid[0, 1, :16] = False
    valid[1, 1] = False
    tail, peak = matches(recent, current, pages, valid)
    for row in range(2):
        for b in range(3):
            context = torch.cat((recent[row, b], current[row, b])).tolist()
            for p in range(2):
                src = pages[row, b, 16 * p : 16 * p + 16].tolist()
                if not valid[row, b, 16 * p]:
                    src = [-1] * 16

                def run(end, stop):
                    n = 0
                    while end > n and stop > n and context[end - 1 - n] == src[stop - 1 - n]:
                        n += 1
                    return n

                for t in range(32):
                    for j in range(16):
                        assert tail[row, b, t, p, j] == run(t + 16, j)
                        expect = max(run(i, j + 1) for i in range(t + 1, t + 17))
                        assert peak[row, b, t, p, j] == expect


@pytest.mark.parametrize("size,total", [("200m", 200693283), ("1b", 994395459)])
def test_capacity(size, total):
    with torch.device("meta"):
        for arm in ARMS:
            cfg = preset(arm, size)
            model = Model(Config(**asdict(cfg)))
            assert sum(p.numel() for p in model.parameters()) == total
            assert sum(model.owners().values()) == total
            baseline = Model(preset(arm, size, alignment=False))
            assert total < 1.02 * sum(baseline.owners().values())


@pytest.mark.parametrize("arm", ["F1", "F2", "H2", "HD"])
@torch.no_grad()
def test_shared_weights_single_search_archive_and_disable(arm):
    base = make(arm, False).eval()
    m = make(arm).eval()
    rng = torch.rand(4)
    torch.manual_seed(751)
    old = Previous(previous_preset(arm, "tiny")).eval()
    assert torch.equal(rng, torch.rand(4))
    for k, v in old.state_dict().items():
        assert torch.equal(v, base.state_dict()[k]) and torch.equal(v, m.state_dict()[k])
    x = torch.randint(96, (1, 320))
    x[:, -6:] = x[:, 8:14]
    state = m.commit(x)
    assert archive_bytes(state) == archive_bytes(old.commit(x))
    expected = base.predict(base.commit(x), generate=False)[0]
    assert torch.equal(expected, old.predict(old.commit(x), generate=False)[0])
    assert torch.equal(
        expected, m.predict(state, diagnostics=dict(no_alignment=True), generate=False)[0]
    )
    with patch.object(lexical, "lookup", wraps=lexical.lookup) as lookup:
        pred, _, _, _ = m.predict(state, generate=False)
        assert lookup.call_count == 1
    assert not torch.equal(expected, pred)
    assert torch.equal(
        m.predict(state, diagnostics=dict(no_copy=True), generate=False)[0],
        old.predict(state, diagnostics=dict(no_copy=True), generate=False)[0],
    )
    if arm in ("F2", "H2"):
        off = m.predict(state, diagnostics=dict(no_feedback=True), generate=False)[0]
        assert torch.equal(off, make(arm[0] + "F").eval().predict(state, generate=False)[0])


@pytest.mark.parametrize("arm", ["F2", "H2", "HD"])
@torch.no_grad()
def test_prefix_isolation_packed_streamed_distinct_decoding_buffer(arm):
    m = make(arm).eval()
    m.copy_head.shift.weight.normal_(std=0.1)
    row = torch.randint(96, (1, 320))
    row[:, 278:293] = row[:, 16:31]
    switched = row.clone()
    switched[:, 291:] = (row[:, 291:] + 53) % 96

    def decode(x):
        blocks = x.view(1, -1, 32)
        rot = m.rotation(blocks)
        plan, bank, *_ = m.prepare(blocks, rot, training_labels=False)
        h = m.denoise(blocks, None, rot, plan, bank)[0]
        return m.score_slots(h, bank, (slice(None), slice(None), slice(None)))

    packed = decode(row)
    assert torch.equal(packed.flatten(1, 2)[:, :292], decode(switched).flatten(1, 2)[:, :292])
    state = m.commit(row[:, 128:288], state=m.commit(row[:, :128]))
    first = m.predict(state, generate=False, prefix=row[:, 288:291])[0]
    torch.testing.assert_close(first, packed[:, 9, 3], atol=5e-6, rtol=1e-5)

    empty = torch.full((1, 1, 32), m.cfg.mask_id)
    rot = m.rotation(empty, 288)
    plan, bank, *_ = m.prepare(empty, rot, False, False, state, read_only=True)
    actual = empty.clone()
    actual[:, 0, :3] = row[:, 288:291]
    h = m.denoise(actual, None, rot, plan, bank)[0]
    assert torch.equal(first, m.score_slots(h, bank, (slice(None), 0, 3)))


def test_gate_training_matches_inference_and_no_page_fallback():
    m = make().eval()
    row = torch.randint(96, (1, 160))
    row[:, 90:102] = row[:, 2:14]
    row[:, :10] = row[:, :1].clone()  # test duplicate ID pooling
    x = row.view(1, -1, 32)
    rot = m.rotation(x)
    plan, bank, *_ = m.prepare(x, rot, training_labels=False)
    h = m.denoise(x, None, rot, plan, bank)[0]
    terms = m.copy_head.terms(h, bank[5])
    assert (terms.log_copy[:, 0] == -torch.inf).all()
    assert (terms.log_keep[:, 0] == 0).all()
    total = terms.log_keep.exp() + terms.log_copy.exp() * terms.pointer.exp().sum(-1)
    torch.testing.assert_close(total, torch.ones_like(total))
    vocab = -m.logits(h).log_softmax(-1).gather(-1, x[..., None]).squeeze(-1)
    loss = m.copy_head.loss(h, bank[5], x, vocab)
    full = m.score_slots(h, bank, torch.ones_like(x, dtype=torch.bool))
    expected = -full.gather(-1, x.view(-1, 1)).view_as(loss)
    torch.testing.assert_close(loss, expected, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(full.exp().sum(-1), torch.ones(x.numel()), atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize("arm", ["H2", "F2", "HD"])
def test_packed_bf16_gradient_and_checkpoint_replay(arm):
    m = make(arm)
    ids = torch.randint(96, (1, 192))
    ids[:, 121:136] = ids[:, :15]
    teacher = torch.randn(1, 192, 32, requires_grad=True) if arm == "HD" else None
    args = architecture.corruption(ids, torch.zeros_like(ids), 40, decoder="ar")

    def step(ck, target):
        m.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            ce, _, _, aux = m(ids, *args, teacher=target, ck=ck, policy=(1, 64, 0))
            cost = ce.mean() / ids.numel() + aux.mean() * 0.01
        cost.backward()
        grads = {}
        for n, p in m.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and torch.isfinite(p.grad).all(), n
                grads[n] = p.grad
        assert grads["copy_head.shift.weight"][:-2].abs().sum() > 0
        assert grads["copy_head.shift.weight"][-2].abs().sum() > 0
        assert grads["copy_head.reliability.weight"].abs().sum() > 0
        return ce.detach(), aux.detach(), grads

    plain = step(False, teacher)
    ck = step(True, teacher)
    torch.testing.assert_close(plain, ck, rtol=1e-5, atol=1e-6)
    if teacher is not None:
        alt = step(True, -teacher)
        assert teacher.grad is None
        assert torch.equal(plain[0], alt[0]) and not torch.equal(plain[1], alt[1])


def test_offset_direction_and_within_page_boundaries_against_double_reference():
    m = make().eval()
    head = m.copy_head
    with torch.no_grad():
        head.shift.weight.normal_(std=0.25)
    row = torch.randint(9, (1, 128))
    row[:, 91:101] = row[:, 16:26]
    x = row.view(1, 4, 32)
    rot = m.rotation(x)
    plan, bank, *_ = m.prepare(x, rot, training_labels=False)
    h = m.denoise(x, None, rot, plan, bank)[0]
    read = bank[5]
    suffix, anchor = matches(read.recent, x, read.ids, read.valid)
    raw = head.shift(h[..., :32]).double()
    offset = raw[..., :-2].softmax(-1) - 1 / 31
    a, b = (2 * raw[..., -2:].sigmoid()).unbind(-1)
    expected = []
    for j in range(16):
        direct = torch.log1p(suffix[..., j].double().pow(4))
        shifted = sum(
            torch.log1p(anchor[..., i].double().pow(4)) * offset[..., j - i + 15, None]
            for i in range(16)
        )
        expected.append(direct * a[..., None] + shifted * b[..., None])
    adjustment = torch.stack(expected, -1).flatten(-2)
    torch.testing.assert_close(h[..., 32:].double(), adjustment, atol=2e-6, rtol=1e-5)


@torch.no_grad()
def test_shifted_unseen_token_copies_with_negative_control():
    from cycle_three.synthetic import direct

    result = direct(n=32)
    assert result["enabled"]["complete"] == result["rows"]
    assert result["disabled"]["complete"] < result["enabled"]["complete"]
    assert result["enabled"]["matched_nll"] < result["disabled"]["matched_nll"]
    assert result["enabled"]["unrelated_nll"] < result["full_trust"]["unrelated_nll"]
