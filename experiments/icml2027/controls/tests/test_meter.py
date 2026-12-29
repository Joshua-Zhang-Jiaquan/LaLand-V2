"""Application accounting must be observational and keep transient reads separate."""

import pytest
import torch

import architecture
import controls
from controls.meter import instrument
import model as block


@pytest.mark.parametrize("family", controls.FAMILIES)
@torch.no_grad()
def test_controls_inference_meter(family):
    torch.manual_seed(174)
    c = controls.preset("tiny", family)
    model = controls.build_model(c).eval()
    ids = torch.randint(c.text_vocab, (2, 128))
    prefix = ids[:, :27]
    record = {}
    counted = instrument(model, record)

    def run(m):
        state = m.commit(ids)
        return m.predict(state, prefix=prefix, return_state=True)

    normal = run(model)
    measured = run(counted)
    for a, b in zip(normal[:4], measured[:4], strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert record["committed_tokens"] == 320
    assert record["d2h_bytes"] == record["h2d_bytes"] == record["state_device_bytes"] == 0
    assert record["state_host_bytes"] >= record["kv_host_bytes"]
    if family in ("dense", "window"):
        length = 160 if family == "dense" else c.window - 1
        assert record["kv_host_bytes"] == 2 * length * 2 * c.layers * c.kv_heads * c.dh * 4
    if family == "linear":
        assert record["kv_host_bytes"] == 0
    if family in ("sparse", "hybrid"):
        assert record["inserted_pages"] == 20 and record["index_queries"] == 10
        assert record["index_host_bytes"] == 2 * 4 * 4096 * 17 * 4
        assert record["index_occupied"] == 20 * 4
        assert record["selected_pages"] == 14
        assert record["cache_hits"] > 0 and record["staged_pages"] == 0
    assert "meter" not in model.__dict__


@pytest.mark.parametrize("persistent", [True, False])
@torch.no_grad()
def test_probe_is_read_only_and_does_not_double_count(persistent):
    c = architecture.preset(
        "tiny",
        retrieval="indexed",
        memory="gated",
        refinement="deterministic",
        rounds=2,
        location="persistent" if persistent else "local",
    )
    m = architecture.build_model(c).eval()
    ids = torch.randint(c.text_vocab, (1, 160))
    prompt = ids[:, :23]
    expected = m.predict(m.commit(ids), prefix=prompt, return_state=True)
    observed = instrument(m)
    counters = {}
    cached = observed.commit(ids, diagnostics={"meter": counters})
    actual = observed.predict(
        cached, prefix=prompt, return_state=True, diagnostics={"meter": counters}
    )
    assert not observed.meter
    for x, y in zip(actual[:4], expected[:4], strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    assert counters["inserted_pages"] == 12
    assert counters["committed_tokens"] == 192
    assert counters["index_queries"] == (6 if persistent else 1)
    assert counters["cache_misses"] == 0
    assert counters["state_host_bytes"] >= counters["archive_host_bytes"] > 0
    assert counters["index_host_bytes"] == 4 * 4096 * 17 * 4


@torch.no_grad()
def test_legacy_dummy_block_is_not_an_insertion():
    m = instrument(block.LaLaLanD(block.tiny(True)).eval())
    ids = torch.randint(96, (1, 128))
    state = m.commit(ids)
    m.predict(state, generate=False)
    y = ids[:, :32].view(1, 1, 32).clone()
    y[:, :, 28:] = m.cfg.mask_id
    m.prepare(y, m.rotation(y, 128), False, True, state, diagnostics={})
    assert m.meter["committed_tokens"] == 128
    assert m.meter["inserted_pages"] == 8
    assert m.meter["index_queries"] == 2


def test_no_instrumented_training():
    with pytest.raises(ValueError, match="eval-mode"):
        instrument(controls.build_model(controls.preset("tiny")))


@torch.no_grad()
def test_pointer_counts_include_completed_ids_and_one_selected_read():
    m = instrument(architecture.build_model(architecture.preset("tiny", copy_dim=64)).eval())
    state = m.commit(torch.randint(96, (2, 128)))
    before = m.meter["archive_host_bytes"]
    assert m.meter["copy_id_host_bytes"] == 2 * 128 * 4
    m.predict(state, prefix=torch.zeros(2, 11, dtype=torch.long), return_state=True)
    assert m.meter["copy_candidates"] == 2 * 32
    assert m.meter["copy_id_host_bytes"] == 2 * 160 * 4
    assert m.meter["archive_host_bytes"] > before
    m.predict(state, generate=False, diagnostics={"no_copy": True})
    assert m.meter["copy_candidates"] == 2 * 32
