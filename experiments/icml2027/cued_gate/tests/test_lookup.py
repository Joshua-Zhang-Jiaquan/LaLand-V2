"""Generated prefixes only. Compare exact ranks, trigger masks and training gradients."""

from unittest import mock

import torch

from architecture import corruption, lexical
from architecture.archive import Pages
from contiguous_gate import reader as previous
from contiguous_gate.tests.test_lookup import _rank, example
from cued_gate import reader
from cued_gate.lookup import _matches, lookup
from cycle_four import model as standard


def test_every_start_and_continuation_boundary():
    # Every legal query start, every full-page record start, including the
    # disallowed final record start. Use full 18-bit IDs and unrelated fillers.
    rows = [(i, j) for i in range(9) for j in range(9)]
    q = torch.full((len(rows), 16), 42, dtype=torch.int32)
    bank = torch.full((len(rows), 2, 16), 43, dtype=torch.int32)
    key = torch.arange(2**18 - 8, 2**18)
    for k, (i, j) in enumerate(rows):
        q[k, i : i + 8] = key
        bank[k, 0, j : j + 8] = key
        bank[k, 1, :8] = key.flip(0)
    suffix, long = _matches(q, bank)
    assert long[:, 0].tolist() == [j <= 7 for _, j in rows]
    assert suffix[:, 0].tolist() == [i == 8 and j <= 7 for i, j in rows]
    assert not (suffix[:, 1] | long[:, 1]).any()
    # A seven-token run and a match split across pages do not suffice.
    bank[:, 0, 7] = 1
    bank[:, 1, :4] = key[4:]
    assert not _matches(q, bank)[1].any()


def fixture():
    x = torch.arange(2 * 286 * 16, dtype=torch.int32).reshape(2, 286, 16) + 50000
    for k, n in enumerate((256, 262, 272, 282)):
        q = torch.arange(16) + 16 * k
        x[:, n - 1] = q
        if k == 0:
            x[0, 0, 1:9] = q[:8]  # Long only.
            x[1, 0, 11:15] = q[12:]  # Suffix only.
        elif k == 1:
            x[0, 2, 7:15] = q[8:]  # Both conditions.
            x[1, 2, 8:] = q[:8]  # Missing continuation.
        elif k == 2:
            x[0, 4, 3:10] = q[:7]
            x[1, 4, 12:] = q[12:]
        else:
            x[0, 6, :5] = q[10:15]
            x[0, 64, :12] = q[:12]  # Local match cannot grant access.
            x[1, 6, :8] = q[:8]
            x[1, 64, :12] = x[1, 72, :12] = q[4:]  # Distant page ranks third.
    return x


def reference(rows):
    floor = max(0, 16 * (len(rows) // 16) - 240)
    native, local = _rank(rows, 0), _rank(rows, floor)
    distant = [p for p in native[:2] if 0 <= p < floor]
    suffix = any(rows[p][i : i + 4] == rows[-1][-4:] for p in distant for i in range(12))
    long = any(
        rows[p][i : i + 8] == rows[-1][j : j + 8]
        for p in distant
        for i in range(8)
        for j in range(9)
    )
    redirect = bool(distant) and not suffix and not long
    return (local if redirect else native), native[:2], local[:2], suffix, long, redirect


def route(x, cuts):
    offset, prior, ids, results = 0, None, None, []
    for stop in cuts:
        new = x[:, offset:stop]
        ids = Pages.append(ids, new)
        info = {}
        pos = torch.arange(offset, stop, 2)
        out, prior = lookup(new, pos, offset, prior, ids, len(x), diagnostics=info)
        assert torch.equal(info["remote_match"], info["suffix_match"] | info["long_match"])
        results.append(
            (
                out,
                info["native_pair"],
                info["local_pair"],
                info["suffix_match"],
                info["long_match"],
                info["redirected"],
            )
        )
        offset = stop
    return tuple(torch.cat(parts, 1) for parts in zip(*results)), prior


def test_reference_streaming_and_future_isolation():
    x = fixture()
    before = x.clone()
    results, table = route(x, [286])
    pieces, split = route(x, [214, 254, 256, 260, 280, 286])
    torch.testing.assert_close(results, pieces)
    assert torch.equal(table, split)
    for k, row in enumerate(x.tolist()):
        for i in range(0, len(row), 2):
            assert tuple(v[k, i // 2].tolist() for v in results) == reference(row[:i])
    selected = [128, 131, 136, 141]
    assert results[3][:, selected].tolist() == [
        [False, True, False, False],
        [True, False, False, False],
    ]
    assert results[4][:, selected].tolist() == [
        [True, True, False, False],
        [False, False, False, False],
    ]
    assert results[5][:, selected].tolist() == [
        [False, False, True, True],
        [False, True, True, False],
    ]
    changed = x.clone()
    changed[:, 256:] = x[:, 255:256]
    mutated, _ = route(changed, [286])
    torch.testing.assert_close(
        tuple(v[:, :129] for v in results), tuple(v[:, :129] for v in mutated)
    )
    assert torch.equal(x, before)


def test_commit_and_read_only_meter():
    x = fixture()[:, :256]
    ids = Pages((x,))
    pos = torch.arange(0, 256, 2)
    d = {}
    out, prior = lookup(x, pos, 0, None, ids, 2, skip=True, diagnostics=d)
    assert out is None and d["lexical"]["gate_queries"] == 0
    _, regular = lexical.lookup(x, pos, 0, None, ids, 2, skip=True)
    assert torch.equal(prior, regular)
    with mock.patch.object(Pages, "fetch", autospec=True, side_effect=Pages.fetch) as calls:
        ranking, same = lookup(None, torch.tensor([256]), 256, prior, ids, 2, diagnostics=d)
    assert same is prior and torch.equal(prior, regular)
    assert [c.args[1].size(-1) for c in calls.call_args_list] == [1, 62]
    assert ranking[:, 0, :2].tolist() == [[0, 254], [0, 254]]
    for name, count in dict(
        posting_probes=62,
        gate_cached_id_slots=2,
        gate_token_comparisons=480,
        gate_pair_checks=420,
        gate_four_checks=312,
        gate_eight_checks=144,
    ).items():
        assert d["lexical"][name] == 2 * count
    out, _ = lookup(None, torch.tensor([0]), 0, None, None, 1, diagnostics=d)
    assert (out == -1).all() and d["lexical"]["gate_queries"] == 0
    assert not d["long_match"].any() and not d["suffix_match"].any()


@torch.no_grad()
def test_all_arm_views_keep_native_activations_on_long_match():
    x = example()
    for arm in standard.ARMS:
        torch.manual_seed(42)
        native = standard.make(arm, "tiny").eval()
        flags = [p.requires_grad for p in native.parameters()]
        gated = reader.view(native)
        former = previous.view(native)
        assert gated.cfg.address_policy == reader.VERSION != previous.VERSION
        assert flags == [p.requires_grad for p in native.parameters()]
        assert not any(p.requires_grad for p in gated.parameters())
        state = native.commit(x)
        y = torch.full((1, 1, 32), native.cfg.mask_id, dtype=torch.long)
        rot = native.rotation(y, x.size(1))

        def read(m):
            return m.prepare(y, rot, False, False, state, seeds=42, read_only=True)[:3]

        old = read(former)
        actual = read(gated)
        assert old[2].tolist() == [[[254, 253]]]
        assert actual[2].tolist() == [[[15, 254]]]
        torch.testing.assert_close(actual, read(native), rtol=0, atol=0)


def test_packed_training_gradients_equal_segmented_native_on_long_match():
    x = torch.cat((example(), torch.arange(1, 33)[None]), 1)
    noise = corruption(x, torch.zeros_like(x), 42, decoder="ar")

    def gradients(factory, policy):
        torch.manual_seed(42)
        m = factory("H2", "tiny")
        loss = m(x, *noise, policy=policy, segment=4096)[0].sum() / x.numel()
        loss.backward()
        grads = [p.grad for p in m.parameters() if p.requires_grad]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        return loss.detach(), grads

    torch.testing.assert_close(
        gradients(standard.make, None), gradients(reader.make, (1, 1024, 0)), rtol=2e-4, atol=2e-6
    )
