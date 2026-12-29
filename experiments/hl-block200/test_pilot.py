import pytest, torch, numpy as np, copy
from data import *
from evaluate import probe, language, select, gate
from model import LaLaLanD, pilot, tiny, adjust, candidates, corruption
from train import optimizer, publish, restore, split_loss, ENDS, STEPS


def test_ownership_budget():
    with torch.device("meta"):
        m = LaLaLanD(pilot())
    assert m.owners() == dict(H=99511040, L=100124800)
    assert sum(w * b for _, w, b in STEPS) == 10**10 and len(ENDS) == 5
    assert sum(w * b for _, w, b in STEPS[:128]) == 67108864
    assert [(w, b) for i, w, b, count in bundles() for _ in range(count)] == [
        (w, b) for _, w, b in STEPS
    ]


def test_global():
    keys = torch.zeros(1, 2000, 2)
    keys[:, :, 1] = 1
    keys[:, 0:8, 0] = 4
    keys[:, 1700:, 0] = 10
    q = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
    pos = torch.tensor([0, 1700])
    ids = candidates(q, keys, pos)
    assert (ids[0, 0] == -1).all() and ids[0, 1, 0] == 0
    assert len(set(ids[0, 1].tolist())) == 16 and ids.max() < 1699
    assert (
        adjust(torch.zeros(1, 1, 1, 1, 1), torch.tensor([[160]]), torch.tensor([[80]])).exp().item()
        == 0.5
    )


def objective(m, x, segment, ck):
    return m(
        x,
        *corruption(x, torch.zeros_like(x, dtype=torch.bool), 123),
        segment=segment,
        group=2,
        ck=ck,
    )


@pytest.mark.parametrize("adj", [True, False])
def test_segment_and_gradient(adj):
    torch.manual_seed(23)
    m = LaLaLanD(tiny(adj))
    x = torch.randint(0, 96, (1, 352))
    ref = objective(m, x, 352, False)
    (ref[0] + ref[1]).backward()
    grads = {k: p.grad.clone() for k, p in m.named_parameters()}
    m.zero_grad()
    actual = objective(m, x, 64, True)
    (actual[0] + actual[1]).backward()
    torch.testing.assert_close(actual, ref, rtol=1e-5, atol=1e-5)
    for k, p in m.named_parameters():
        torch.testing.assert_close(p.grad, grads[k], atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("adj", [False, True])
def test_causality_cache(adj):
    torch.manual_seed(7)
    m = LaLaLanD(tiny(adj)).eval()
    with torch.no_grad():
        x = torch.randint(0, 96, (1, 384))
        prefix = m.commit(x[:, :256])
        cached = m.commit(x[:, 256:320], prefix)
        first, y, pages, _ = m.predict(cached)
        again = m.predict(m.commit(x[:, :320]))
        torch.testing.assert_close(first, again[0])
        assert torch.equal(y, again[1]) and y.max() < 96 and pages.max() < 19
        for data in (x, torch.cat((x[:, :320], x[:, 320:].roll(1, 1)), 1)):
            blocks = data.view(1, -1, 32)
            rot = m.rotation(blocks)
            plan, bank, ids, _, _ = m.prepare(blocks, rot)
            h, _, _ = m.denoise(
                torch.full_like(blocks, m.cfg.mask_id), x.new_full((1, 12), 4), rot, plan, bank
            )
            torch.testing.assert_close(first, m.logits(h[:, 10, 0]), atol=1e-5, rtol=1e-5)
            assert torch.equal(pages, ids[:, 10])
        with pytest.raises(ValueError):
            m.commit(torch.full_like(x, 99))
        assert torch.isfinite(m.predict(None)[0]).all()


def test_checkpoint(tmp_path):
    m = LaLaLanD(tiny())
    opt = optimizer(m, False)
    ids = torch.randint(0, 96, (1, 320))

    def train():
        opt.zero_grad()
        vals = objective(m, ids, 64, True)
        (vals[0] + vals[1]).backward()
        opt.step()
        return [x.detach().clone() for x in m.parameters()]

    train()
    p = tmp_path / "last.pt"
    publish(p, m, opt, dict(step=1))
    expected = train()
    restore(p, m, opt, dict(step=1))
    for a, b in zip(expected, train()):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    with pytest.raises(ValueError):
        restore(p, m, opt, dict(step=2))
    with p.open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError):
        restore(p, m, opt, dict(step=1))


def test_corruption():
    x = torch.randint(0, 96, (1, 256))
    a = torch.zeros_like(x, dtype=torch.bool)
    a[:, 128:132] = True
    mask, t, w = corruption(x, a, 2)
    assert mask[0, 4].all() and w.sum() == 4
    assert abs(float(split_loss((torch.tensor(4.0), 0.0, 0.0), 32, True, 32)) - 0.00125) < 1e-7


def test_farthest():
    doc = np.random.default_rng(33).integers(0, 500, (524288,), dtype=np.uint32)
    for j in [0, 9]:
        x, y, pos = probe(doc, 524288, j, 1)
        assert 524288 - 40 - (pos + 12) > 262144 and x.shape == (4, 524256)
        assert np.array_equal(x[0, pos + 8 : pos + 12], y[0])
        assert np.array_equal(x[0, -8:], x[0, pos : pos + 8])


def test_bf16():
    m = LaLaLanD(tiny(True))
    x = torch.randint(0, 96, (1, 320))
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        a, r, mass = objective(m, x, 64, True)
        (a + r).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


def test_decision():
    from evaluate import DOMAINS

    a = dict(
        hours=1,
        domains={d: dict(short=[5], net=2, region_hit=14, hit=1) for d in DOMAINS},
        rows=[dict(domain=d, id=i, long=[5.0]) for d in DOMAINS for i in range(64)],
    )
    b = copy.deepcopy(a)
    b["hours"] = 0.9
    assert gate(a, b) and select(a, b)["winner"] == "B"
    b["domains"]["english"]["net"] = 1
    assert not gate(b, a) and select(a, b)["winner"] == "A"
    for x in b["rows"]:
        x["long"][0] = 4.0
    assert select(a, b)["winner"] == "B" and select(b, a)["winner"] == "A"
    b["domains"]["english"]["net"] = 2
    b["domains"]["chinese"]["short"][0] = 5.11
    assert not gate(b, a)
    b["rows"].pop()
    with pytest.raises(ValueError):
        select(a, b)


def test_quota():
    from dispatch import permitted, PROJECT

    other = dict(name="other", gpu_count=8, project_id="elsewhere")
    assert permitted([other]) and not permitted([other, other])
    assert not permitted([dict(other, project_id=PROJECT)])
    assert not permitted([dict(other, name="laland-v2-r2")])


def test_shuffled_development():
    from evaluate import language_indices

    rows = [dict(domain=d) for d in ("zh", "en") * 20]
    en, zh = language_indices(rows)
    assert en == list(range(1, 40, 2)) and zh == list(range(0, 40, 2))
    with pytest.raises(ValueError):
        language_indices(rows[:-1])


@pytest.mark.parametrize("policy", [(0, 31, 0), (1, 128, 50)])
def test_packed_gradients(policy):
    from pack import assign

    links = [False, True, True, False, False, False, False, False]
    assert sorted(sum([assign(links, j, 2) for j in range(2)], [])) == list(range(8))
    torch.manual_seed(79)
    m = LaLaLanD(tiny(True))
    ids = torch.randint(0, 96, (4, 352))
    answers = torch.zeros_like(ids, dtype=torch.bool)
    answers[-1, 128:132] = True
    noise = [corruption(ids[i : i + 1], answers[i : i + 1], 42 + i) for i in range(4)]
    ref = [m(ids[i : i + 1], *noise[i], segment=96) for i in range(4)]
    cost = sum(split_loss(out, 4, i == 3, 4) for i, out in enumerate(ref))
    cost.backward()
    grads = {n: p.grad.clone() for n, p in m.named_parameters()}
    m.zero_grad(set_to_none=True)
    v, r, mass = m(ids, *(torch.cat(x) for x in zip(*noise)), policy=policy)
    for i, out in enumerate(ref):
        torch.testing.assert_close(v[i], out[0], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(r[i], out[1], rtol=1e-5, atol=1e-5)
    (0.99 * v[:3].mean() + 0.01 * v[3] / 4 + 0.05 * r.mean()).backward()
    for n, p in m.named_parameters():
        torch.testing.assert_close(p.grad, grads[n], rtol=1e-4, atol=2e-5)


def test_calibration():
    from pack import choose

    slow = dict(rate=10, min_board=0.94, max_board=0.96)
    fast = dict(rate=100, min_board=0.8, max_board=0.83)
    safe = dict(rate=98, min_board=0.92, max_board=0.95)
    assert choose([dict(oom=True)]) is None
    assert choose([fast, slow]) == fast
    assert choose([fast, safe, dict(rate=103, min_board=0.95, max_board=0.99)]) == safe


def test_retune():
    from pack import choose

    near = dict(rate=409000, min_board=0.901, max_board=0.92)
    safer = dict(rate=407000, min_board=0.927, max_board=0.94)
    assert choose([near, safer, dict(rate=420000, min_board=0.94, max_board=0.976)]) == safer
