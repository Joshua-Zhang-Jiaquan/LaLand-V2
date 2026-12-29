"""Synthetic-only paired tests. The reference may use an extra lookup or force as an oracle."""

import gc
from unittest.mock import patch
import weakref

import numpy as np
import pytest
import torch
from torch.nn import functional as F
from torch.utils._pytree import tree_flatten

from architecture import build_model, lexical, preset
from architecture.archive import Pages
from bridge_probe.conditional import ConditionalIndex
from chain_dev import generate, language as original, mix
from chain_pointer import receipts
from chain_transfer import training
from content_reader import panel
from evaluation import development as dev, linked
import shared_reader as sr


def example(both=True):
    torch.manual_seed(8434)
    model = build_model(
        preset(
            "tiny",
            retrieval="lexical",
            supervision="none",
            memory="additive",
            correction="surviving",
            copy_dim=64,
            encoder_layers=1,
            denoiser_layers=1,
        )
    ).eval()
    # Only the public, artificial-ID reader. No checkpoint or fitted selector.
    pointer = mix.Frozen.__new__(mix.Frozen)
    pointer.reader = receipts.synthetic_reader()
    pointer.coef = torch.zeros(17, dtype=torch.float64)
    pointer.coef[0] = 1 if both else -1
    x = np.random.default_rng(8).integers(48, 96, size=1024, dtype="<u4")
    x[:16] = np.arange(16)
    x[128:140] = np.arange(8, 20)
    x[504:512] = np.arange(8)
    x[512:516] = np.arange(16, 20)
    return model, pointer, x


def autocast(low):
    return torch.autocast("cpu", dtype=torch.bfloat16, enabled=low, cache_enabled=False)


def equal(a, b):
    x, u = tree_flatten(a)
    y, v = tree_flatten(b)
    assert u == v
    for i, j in zip(x, y, strict=True):
        if torch.is_tensor(i):
            assert i.dtype == j.dtype and torch.equal(i, j)
        else:
            assert i == j


def choices(prefix, route):
    decision = ConditionalIndex().extend(prefix).compare_routes()
    pair = decision.protected if route == "protected" else decision.lexical
    return list(pair), training.take(prefix, pair)


@pytest.mark.parametrize("low", [False, True])
@pytest.mark.parametrize("route", sr.ROUTES)
@torch.inference_mode()
def test_read_and_four_reveals_against_native_and_oracle_pair(low, route):
    m, r, x = example()
    prefix, seed = x[:512], 823
    pair, sources = choices(prefix, route)
    assert (pair == [0, 8]) == (route == "protected")
    with autocast(low):
        seq = dev._tensor(m, prefix[None])
        state = m.commit(seq)
        forced = pair if route == "protected" else None
        mode = "protected" if forced else "learned"
        expected, meta = linked._read(m, state, seed, mode, forced)
        assert meta["pages"] == pair
        mass, top, use = r.address([sources])
        mixed = generate.Reader(m, expected[2], mass)
        baseline = m.predict(
            state, seed=seed, diagnostics={"force": torch.tensor([[pair]])} if forced else {}
        )
        stream = sr.Stream(m, r, route).commit(seq)
        ready = stream.prepare(seed)
        equal(expected, ready.prepared)
        equal(ready.mass, mass)
        assert torch.equal(ready.top[0], top)
        assert int(ready.use) == int(use)
        assert ready.pair.tolist() == [[pair]]
        generated = ready.generate()
        assert torch.equal(generated["native"].tokens, baseline[1][0])
        assert torch.equal(generated["native"].first, baseline[0])
        assert torch.equal(ready.pair[:, 0], baseline[2])
        assert torch.equal(
            ready.prepared[2][1], state.keys.token_read(torch.tensor([[[31, *pair]]]))
        )
        assert torch.equal(
            ready.prepared[2][2], state.values.token_read(torch.tensor([[[31, *pair]]]))
        )
        assert torch.equal(ready.prepared[2][5].ids, torch.tensor(sources[1]).reshape(1, 1, 32))
        for name, model in (("native", m), ("mixed", mixed)):
            ids, first, masked = linked._predict(model, expected, seed)
            assert torch.equal(generated[name].tokens[:4], ids)
            assert torch.equal(generated[name].first, first)
            assert torch.equal(generated[name].masked, masked)
        for n in (3, 4):
            target = dev._tensor(m, x[512 : 512 + n])
            stale = dev._tensor(m, x[133:137])
            observation = sr.score(ready, target, stale)
            assert observation["native"] == linked._score(m, expected, seed, target, stale)
            assert observation["mixed"] == linked._score(mixed, expected, seed, target, stale)
            assert observation["changed_companion"] == int(bool(forced))
            assert observation["pair"] == pair


@pytest.mark.parametrize("route", sr.ROUTES)
@torch.inference_mode()
def test_actual_index_calls_and_storage_scope(route):
    m, r, x = example(False)
    calls = []
    orig_fetch = Pages.fetch
    orig_choose = ConditionalIndex.compare_routes
    lookups = []

    def fetch(self, ids):
        calls.append((self.chunks[0].dtype, ids.tolist()))
        return orig_fetch(self, ids)

    def choose(self):
        lookups.append(self.size)
        return orig_choose(self)

    with (
        autocast(True),
        patch.object(ConditionalIndex, "compare_routes", choose),
        patch.object(lexical, "lookup", wraps=lexical.lookup) as native,
        patch.object(Pages, "fetch", fetch),
        patch.object(training, "take", side_effect=AssertionError("second ID read")),
        patch.object(r, "address", wraps=r.address) as address,
    ):
        stream = sr.Stream(m, r, route)
        prev = 0
        for index, cut in enumerate((512, 768), 1):
            stream.commit(dev._tensor(m, x[None, prev:cut]))
            assert not calls
            if route == "protected":
                assert stream.past.index is None
                raw = stream.past.copy_ids.chunks[0]
                assert raw.data_ptr() == stream.core.indices[0].tokens.ctypes.data
            before = torch.get_rng_state().clone()
            ready = stream.prepare(937)
            pair = ready.pair[0, 0].tolist()
            assert len(calls) == (3 if route == "protected" else 5)
            assert [row[1] for row in calls[-3:]] == [
                [[[cut // 16 - 1, *pair]]],
                [[[cut // 16 - 1, *pair]]],
                [[pair]],
            ]
            assert calls[-1][0] == torch.int32
            assert address.call_count == index
            query, selected, positions = address.call_args.args[0][0]
            assert positions.tolist() == pair
            np.testing.assert_array_equal(query, x[cut - 16 : cut])
            np.testing.assert_array_equal(selected, x[:cut].reshape(-1, 16)[pair])
            assert not ready.use.item()
            assert (ready.mass.ids[:, 16:] == -1).all()
            # No disabled second page removed from the deployed K/V or copy bank.
            assert (ready.prepared[2][5].ids >= 0).all()
            calls.clear()
            sr.score(ready, dev._tensor(m, x[cut : cut + 4]))
            assert not calls and torch.equal(before, torch.get_rng_state())
            assert lookups == ([32, 48][:index] if route == "protected" else [])
            assert native.call_count == (0 if route == "protected" else 2 * index)
            assert address.call_count == index
            row = ready.work[0]
            sr.validate_work(row, route, start=prev, stop=cut, queries=1)
            assert row["duplicate_ids"] == 32 - np.unique(selected).size
            for key in (
                "pointer_extra_lookups",
                "copy_id_pages",
                "duplicate_pages",
                "indexed_pages",
                "raw_used_bytes",
            ):
                with pytest.raises(ValueError):
                    sr.validate_work(
                        {**row, key: row[key] + 1}, route, start=prev, stop=cut, queries=1
                    )
            prev = cut


@pytest.mark.parametrize("route", sr.ROUTES)
@torch.inference_mode()
def test_causal_suffix_all_positions_duplicate_mass_and_unseen_future(route):
    m, r, x = example()
    docs = np.stack([x, np.full_like(x, 18)])
    # Put the first changed-companion case at the start of this suffix.
    docs = docs[:, :768]
    seq = dev._tensor(m, docs)
    q = 8
    oracle = [choices(row[:cut], route) for row in docs for cut in range(512, 768, 32)]
    pairs = torch.tensor([o[0] for o in oracle]).view(2, q, 2)
    mass, top, use = r.address([o[1] for o in oracle])
    with autocast(True):
        stream = sr.Stream(m, r, route).commit(seq[:, :512])
        ready = stream.prepare_suffix(seq[:, 512:])
        assert torch.equal(ready.pair, pairs)
        equal(ready.mass, mass)
        assert ready.work[1]["duplicate_ids"] == 31 * q
        for row in ready.work:
            sr.validate_work(row, route, start=0, stop=768, queries=q)
        gold = seq[:, 512:].view(2, q, 32)
        base, mixed = ready.causal(gold)
        assert torch.equal(base[:, :, 4:], mixed[:, :, 4:])
        state = m.commit(seq[:, :512])
        rot = m.rotation(gold, 512)
        diag = {"force": pairs} if route == "protected" else {}
        plan, bank, selected, _, _ = m.prepare(gold, rot, False, False, state, diagnostics=diag)
        assert torch.equal(selected, pairs)
        equal(ready.prepared, (rot, plan, bank))
        for k in range(32):
            observed = gold.clone()
            observed[:, :, k:] = m.cfg.mask_id
            h, _, _ = m.denoise(observed, observed.new_full((2, q), 4 - k // 8), rot, plan, bank)
            scores = m.score_slots(h, bank, k).flatten(0, 1)
            label = gold[:, :, k].flatten()
            nll = F.cross_entropy(scores, label, reduction="none")
            assert torch.equal(base[:, :, k].flatten(), nll.double())
            if k < 4:
                # Direct normalized full-vocabulary mixture, adding every duplicate separately.
                p = scores.double().softmax(-1)
                add = torch.zeros_like(p).scatter_add_(-1, mass.ids.clamp_min(0), mass.value[:, k])
                out = p * (1 - 0.5 * mass.total()[:, k, None]) + 0.5 * add
                torch.testing.assert_close(out.sum(-1), torch.ones(len(p), dtype=p.dtype))
                losses = -out.gather(-1, label[:, None]).log().flatten()
                torch.testing.assert_close(mixed[:, :, k].flatten(), losses, rtol=1e-6, atol=1e-6)
        rows = sr.language(m, r, docs, 768, route=route)
        for i, row in enumerate(rows):
            assert row["pairs"] == pairs[i].tolist()
            assert row["native_nll"] == float(base[i].sum())
            assert row["mixed_nll"] == float(mixed[i].sum())
            assert row["inactive_nll"] == float(base[i, :, 4:].sum())
            assert row["delta"] == pytest.approx(float((mixed[i] - base[i]).sum()), abs=1e-10)
            assert row["use_both"] == int(use.view(2, q)[i].sum())
        if route == "native":
            assert torch.equal(
                original.causal(m, seq, pairs.tolist()), base[:, :, :4].flatten(0, 1)
            )
        # Current labels after slot 9 and every later block change. All earlier
        # scores, the current read and the current predicted address must match.
        alternate = seq.clone()
        alternate[0, 512 + 32 * 2 + 10 :] = (alternate[0, 512 + 32 * 2 + 10 :] + 3) % 96
        other = sr.Stream(m, r, route).commit(alternate[:, :512]).prepare_suffix(alternate[:, 512:])
        base2, mixed2 = other.causal(alternate[:, 512:].view(2, q, 32))
        assert torch.equal(other.pair[:, :3], ready.pair[:, :3])
        assert torch.equal(other.prepared[1][:, :3], ready.prepared[1][:, :3])
        assert torch.equal(other.mass.value[:3], ready.mass.value[:3])
        for a, b in ((base, base2), (mixed, mixed2)):
            assert torch.equal(a[0].flatten()[:74], b[0].flatten()[:74])
            assert torch.equal(a[1], b[1])
        with pytest.raises(ValueError):
            stream.commit(seq[:, :32])


@pytest.mark.parametrize("route", sr.ROUTES)
@torch.inference_mode()
def test_scoring_wrappers_consume_only_clean_prefix(route):
    m, r, x = example()
    annotations = [
        dict(answer=(512, 516), evidence=[0, 128]),
        dict(answer=(768, 771), evidence=[128, 256]),
    ]
    state = None
    with autocast(True):
        rows = sr.document(m, r, x, annotations, "update", 73, route=route)
        prev = 0
        for j, (ann, row) in enumerate(zip(annotations, rows, strict=True)):
            cut, end = ann["answer"]
            pair, sources = choices(x[:cut], route)
            state = m.commit(dev._tensor(m, x[None, prev:cut]), state)
            mass, top, use = r.address([sources])
            forced = pair if route == "protected" else None
            prepared, _ = linked._read(
                m, state, 73 + j, "protected" if forced else "learned", forced
            )
            reference = generate.Reader(m, prepared[2], mass)
            old = ann["evidence"][0]
            target = dev._tensor(m, x[cut:end])
            stale = dev._tensor(m, x[old + 8 : old + 12])
            assert row["native"] == linked._score(m, prepared, 73 + j, target, stale)
            assert row["mixed"] == linked._score(reference, prepared, 73 + j, target, stale)
            assert row["pair"] == pair
            assert row["addressed"] == int((top[0, : end - cut] == target).all())
            assert row["use_both"] == int(use)
            sr.validate_work(row["work"], route, start=prev, stop=cut, queries=1)
            prev = cut
        alternate = x.copy()
        alternate[512:] = (alternate[512:] + 7) % 96
        changed = sr.document(m, r, alternate, [dict(answer=(512, 515))], "any", 73, route=route)[0]
        for field in ("pair", "changed_companion", "use_both", "work"):
            assert changed[field] == rows[0][field]
        single = sr.single(m, r, x, 0, 3, route=route, n=1024)
        ident, prefixes, labels = panel.inputs(x, 0, 3, n=1024)
        assert single["identity"] == ident
        assert list(single["scores"]) == list(panel.CONDITIONS)
        for name, prefix, label in zip(panel.CONDITIONS, prefixes, labels, strict=True):
            answer = single["scores"][name]
            assert answer["pair"] == choices(prefix, route)[0]
            sr.validate_work(answer["work"], route, start=0, stop=len(prefix), queries=1)
            assert ("stale" in answer["native"]) == (name == "latest")
            assert answer["tokens"] == len(label)
        if route == "native":
            expected = dev.retrieval_row(m, x, 1024, 0, 3)
            assert single["scores"]["original"]["native"]["first_nll"] == pytest.approx(
                expected["nll"]
            )
            assert single["scores"]["original"]["native"]["exact"] == expected["exact"]


@pytest.mark.parametrize("route", sr.ROUTES)
@torch.inference_mode()
def test_longer_than_internal_commit_piece_and_lifetime(route):
    m, r, x = example()
    seq = dev._tensor(m, np.tile(x, (1, 6)))
    with autocast(True):
        stream = sr.Stream(m, r, route)
        stream.commit(seq[:, :5088])
        past = stream.past
        ready = stream.prepare(41)
        expected = choices(seq[0, :5088].numpy(), route)[0]
        assert ready.pair[0, 0].tolist() == expected
        sr.validate_work(ready.work[0], route, start=0, stop=5088, queries=1)
        saved = [t.clone() for t in tree_flatten(past)[0] if torch.is_tensor(t)]
        result = ready.generate()
        stream.commit(seq[:, 5088:])
        second = stream.prepare(50)
        assert second.pair[0, 0].tolist() == choices(seq[0].numpy(), route)[0]
        sr.validate_work(second.work[0], route, start=5088, stop=6144, queries=1)
        equal(result, ready.generate())
        # Extending the same storage cannot mutate a previously prepared prefix.
        equal(saved, [t for t in tree_flatten(past)[0] if torch.is_tensor(t)])
        enabled = gc.isenabled()
        try:
            gc.disable()
            ref = weakref.ref(stream.core)
            raw = weakref.ref(stream.core.raw) if route == "protected" else None
            del past, ready, second, stream
            assert ref() is None
            if raw:
                assert raw() is None
        finally:
            if enabled:
                gc.enable()


def test_reject_unapproved_interventions_or_invalid_streams():
    m, r, x = example()
    seq = dev._tensor(m, x[None])
    with pytest.raises(ValueError):
        sr.Stream(m, r, "permissive")
    for invalid in (seq[:, :15], seq[:, :33], seq.int(), seq - 100, seq + 100):
        with pytest.raises(ValueError):
            sr.Stream(m, r, "protected").commit(invalid)
    with pytest.raises(ValueError):
        sr.Stream(m.train(), r, "native").commit(seq)
    m.eval()
    stream = sr.Stream(m, r, "protected").commit(seq[:, :32])
    with pytest.raises(ValueError):
        stream.prepare()
    stream.commit(seq[:, 32:64])
    first = stream.prepare()
    assert first.pair.max() < 3
    with pytest.raises(ValueError):
        stream.prepare()
    with pytest.raises(ValueError):
        stream.commit(seq.repeat(2, 1))
    with pytest.raises(ValueError):
        first.causal(seq[:, :31])
    for invalid in ([2, 2], [3, 2], [2, -1]):
        with patch.object(ConditionalIndex, "compare_routes", lambda self: FakeChoice(invalid)):
            with pytest.raises(ValueError):
                sr.Stream(m, r, "protected").commit(seq[:, :64]).prepare()


class FakeChoice:
    def __init__(self, pair):
        self.lexical = self.protected = pair


@pytest.mark.parametrize("bad_round", [2, 3, 4])
def test_later_nonfinite_reveal_rejected(bad_round):
    model, reader, x = example()
    stream = sr.Stream(model, reader, "native").commit(dev._tensor(model, x[:512][None]))
    ready = stream.prepare(9000)
    original = model.score_slots
    seen = []

    def fault(h, bank, selection, *, copy=True):
        logits = original(h, bank, selection, copy=copy)
        if isinstance(selection, torch.Tensor) and selection.dtype == torch.bool:
            seen.append(1)
            if len(seen) == bad_round:
                assert logits.numel() > 0
                logits = logits.clone()
                logits.reshape(-1)[0] = float("nan")
        return logits

    with patch.object(model, "score_slots", side_effect=fault):
        with pytest.raises(ValueError, match="nonfinite generation"):
            ready.generate()
    assert len(seen) == bad_round


def test_native_extra_check_all_inactive_slots():
    from shared_dev.worker import independent

    model, reader, x = example()
    docs = np.stack([x, np.roll(x, 2)])
    with torch.inference_mode(), autocast(True):
        estimates = sr.language(model, reader, docs, 1024, route="native")
        check = independent(model, docs, 1024, estimates)
        assert len(check["native_inactive"]) == 2
        estimates[0]["inactive_nll"] += 1
        with pytest.raises(ValueError, match="independent inactive"):
            independent(model, docs, 1024, estimates)
