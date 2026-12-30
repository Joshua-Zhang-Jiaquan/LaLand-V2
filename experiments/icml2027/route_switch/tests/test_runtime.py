"""Tiny synthetic streams. The two independent parents run only as test oracles."""

from fractions import Fraction
from unittest.mock import patch

import pytest
import torch

from chain_dev import mix
from chain_pointer.reader import Prediction
from chain_transfer import selector, training
from shared_reader import Stream as Parent
from shared_reader.tests.test_shared import autocast, equal, example
from signature_gate import core
from route_switch.runtime import Stream


def source(accept=True, *, deterministic=True):
    model, reader, ids = example()

    # Deterministic proposals on the synthetic second page make the branch test
    # independent of a trained pointer's confidence. Use the original selector,
    # signature feature extractor, integer cutoff and half-strength mixing code.
    def relay(pair):
        values = torch.zeros(len(pair.visible), 32, 32)
        for k in range(4):
            values[:, k, 24 + k] = 1.0
        return Prediction(values)

    if deterministic:
        reader.reader = relay
    item = training.take(ids[:512], (0, 8))
    key = core.vector(selector.features(mix.collect([item]))[0].long().tolist())
    signature = core.Model([1] + [0] * 16, [[key.hex(), 5, 6, 1]])
    # Signature posterior is exactly 3/4. A threshold tie must decline even
    # though the companion affine rule accepts.
    gate = core.Cutoff(0, Fraction(2, 3) if accept else Fraction(3, 4))
    return (model, reader, signature, gate), torch.tensor(ids.astype("int64"))[None]


def parents(args, prefix, suffix=None):
    for name in ("native", "protected"):
        stream = Parent(*args[:2], name)
        # Match the accumulation boundaries used by the reader under test.
        if suffix is None:
            yield stream.commit(prefix[:, :256]).commit(prefix[:, 256:]).prepare(481)
        else:
            yield stream.commit(prefix).prepare_suffix(suffix)


def trace(stream, obj, method, events):
    original = getattr(obj, method)

    def logged(*args, **kw):
        events.append((method, stream.core.tokens))
        return original(*args, **kw)

    return patch.object(obj, method, logged)


@pytest.mark.parametrize("accept", [True, False])
@pytest.mark.parametrize("bf16", [True, False])
@torch.inference_mode()
def test_one_search_and_one_bank_before_four_reveals(accept, bf16):
    args, x = source(accept)
    with autocast(bf16):
        lexical, protected = parents(args, x[:, :512])
        reference = protected if accept else lexical
        assert not torch.equal(lexical.pair, protected.pair)
        stream = Stream(*args).commit(x[:, :256]).commit(x[:, 256:512])
        events = []
        with (
            trace(stream, stream.core.indices[0], "compare_routes", events),
            trace(stream, stream.core.observer, "address", events),
            trace(stream, stream.core, "_partition", events),
            trace(stream, stream.core, "_copy", events),
        ):
            ready = stream.prepare(481)
            assert ready.decisions[0].affine and ready.decisions[0].lookup is accept
            assert ready.accepted.tolist() == [[accept]]
            equal(ready.lexical, lexical.pair)
            equal(ready.protected, protected.pair)
            equal(ready.pair, reference.pair)
            equal(ready.prepared, reference.prepared)
            assert (ready.address is not None) == accept
            if accept:
                equal(ready.address, protected.mass)
            result = ready.generate()
            assert events == [
                (name, 512) for name in ("compare_routes", "address", "_partition", "_copy")
            ]
        equal(result, reference.generate()["mixed" if accept else "native"])
        work = ready.work
        assert work["index_queries"] == work["protected_queries"] == work["gate_decisions"] == 1
        assert work["native_queries"] == 0 and work["lexical_pairs_reused"] == 1
        assert work["bank_preparations"] == work["prepared_blocks"] == 1
        assert work["gate_visible_pages"] == work["pointer_extra_lookups"] == 1
        assert work["gate_id_pages"] == work["copy_id_pages"] == 2
        assert work["key_pages"] == work["value_pages"] == 3
        assert work["accepted"] == int(accept) and work["declined"] == int(not accept)
        assert work["reveal_rounds"] == 4 and work["generated_slots"] == 32
        assert stream.past.index is None
        # The next clean commit is independent of the decoded answer.
        again = stream.commit(x[:, 512:608]).prepare(481)
        assert again.work["committed_pages"] == 6 and again.work["index_queries"] == 1
        equal(again.lexical, next(parents(args, x[:, :608])).pair)


@torch.inference_mode()
def test_mixed_suffix_all_shifted_slots_and_strict_prefix():
    args, x = source()
    prefix, suffix = x[:, :512], x[:, 512:608]
    gold = suffix.reshape(1, 3, 32)
    with autocast(True):
        stream = Stream(*args).commit(prefix)
        events = []
        with (
            trace(stream, stream.core.observer, "address", events),
            trace(stream, stream.core, "_partition", events),
        ):
            ready = stream.prepare_suffix(suffix)
            scored = ready.causal(gold)
        assert events == [("address", 512), ("address", 544), ("address", 576), ("_partition", 608)]
        assert ready.accepted.tolist() == [[True, False, False]]
        native, protected = parents(args, prefix, suffix)
        equal(ready.lexical, native.pair)
        equal(ready.protected, protected.pair)
        condition = ready.accepted[..., None]
        equal(ready.pair, torch.where(condition, protected.pair, native.pair))
        base, _ = native.causal(gold)
        _, mixed = protected.causal(gold)
        equal(scored, torch.where(condition, mixed, base))
        assert scored.shape == (1, 3, 32) and scored.dtype == torch.float64
        assert ready.work["causal_slots"] == 96 and ready.work["mixed_causal_slots"] == 4
        assert ready.work["key_pages"] == ready.work["value_pages"] == 9
        assert ready.work["gate_id_pages"] == ready.work["copy_id_pages"] == 6
        assert ready.work["index_queries"] == ready.work["prepared_blocks"] == 3
        assert ready.work["bank_preparations"] == 1
        # Changing this block's unrevealed suffix and all later blocks cannot
        # change this decision, or any score before the first changed label.
        changed = suffix.clone()
        changed[:, 7:] = (changed[:, 7:] + 35) % args[0].cfg.text_vocab
        alt = Stream(*args).commit(prefix).prepare_suffix(changed)
        assert ready.decisions[0] == alt.decisions[0]
        equal(ready.pair[:, 0], alt.pair[:, 0])
        equal(scored[:, 0, :7], alt.causal(changed.reshape_as(gold))[:, 0, :7])
        with pytest.raises(ValueError):
            ready.generate()
        with pytest.raises(ValueError):
            stream.commit(x[:, :32])


@torch.inference_mode()
def test_no_targets_or_repeated_boundary_and_incomplete_proposal():
    args, x = source()
    args[1].reader = lambda pair: Prediction(torch.zeros(len(pair.visible), 32, 32))
    stream = Stream(*args)
    with pytest.raises(ValueError):
        stream.commit(x[:, :64].expand(2, -1))
    with pytest.raises(ValueError):
        stream.commit(x[:, :32]).prepare()
    stream.commit(x[:, 32:512])
    with pytest.raises(TypeError):
        stream.prepare(target=x[:, 512:516])
    ready = stream.prepare()
    assert not ready.decisions[0].eligible and not ready.decisions[0].lookup
    equal(ready.pair, ready.lexical)
    with pytest.raises(ValueError):
        stream.prepare()


@torch.inference_mode()
def test_original_artificial_id_reader_on_untouched_proposal():
    args, x = source(deterministic=False)
    with autocast(False):
        stream = Stream(*args).commit(x[:, :256]).commit(x[:, 256:512])
        ready = stream.prepare(481)
        lexical, protected = parents(args, x[:, :512])
        complete = core.complete(protected.top[0, 0].tolist())
        assert ready.decisions[0].eligible == ready.decisions[0].lookup == complete
        reference = protected if complete else lexical
        equal(ready.prepared, reference.prepared)
        if complete:
            equal(ready.address, protected.mass)
        equal(ready.generate(), reference.generate()["mixed" if complete else "native"])
