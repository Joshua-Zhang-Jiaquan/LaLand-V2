"""Tiny CPU and meta checks. No actual corpus, result files, or device probes."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from training import train
from transfer_readiness import capacity, protocol


def test_catalog_and_all_exact_exposures():
    data = protocol.catalog()
    assert data["dry_only"] and not data["ready_to_train"] and data["blockers"]
    assert data["parameter_range"] == [1011004928, 1014125345]
    assert (data["looped"], data["single"]) == (9, 23)
    assert data["pairs_passing_size"] == data["possible_combinations"] == 207
    assert data["maximum_pair_gap"] == pytest.approx(0.0030864508308311627)
    assert data["impossible_native_batch8_on_80_gib"] == ["34-dense", "37-sparse", "38-hybrid"]
    models = {v["label"]: v for v in data["models"]}
    for label in data["impossible_native_batch8_on_80_gib"]:
        assert models[label]["prefill_kv_floor"]["batch8_bytes"] == 144 * capacity.GIB
    assert models["21-local"]["prefill_kv_floor"]["batch8_bytes"] == 4 * capacity.GIB
    assert models["35-window"]["prefill_kv_floor"]["batch1_bytes"] == 2 * 1023 * 36 * 256 * 2
    assert models["36-linear"]["prefill_kv_floor"]["batch1_bytes"] == 0
    assert models["37-sparse"]["memory"]["buffers_bytes"] == 512 * 48 * 4
    assert models["23-latent"]["memory"]["frozen_teacher_bytes"] == 199635840 * 4
    assert models["21-local"]["memory"]["frozen_teacher_bytes"] == 0
    assert models["30-flat-ar-loop"]["memory"]["frozen"] == 393216 + 6144
    latent = models["23-latent"]["memory"]
    assert latent["parameters"] == 1013403937 and latent["frozen"] == 393216
    assert latent["buffers_bytes"] == 640 * 256 * 4 and not latent["persistent_buffers_bytes"]
    assert latent["optimizer_bytes"] == 8104086896
    assert latent["per_replica_static_bytes"] == 17008944248
    assert latent["checkpoint_tensor_bytes"] == 12157702644
    from long_training.worker import decisions

    pins = [128, 512]
    state = dict(pins=pins, cost_steps={})
    writes = 0
    for row in data["curriculum"]["stages"]:
        mandated = {row[key] for key in ("first", "replay", "profile", "end")}
        for step in range(row["first"], row["end"] + 1):
            until = row["profile"] if step <= row["profile"] else row["end"]
            due, *_ = decisions(step, until, state, 0.0, [], False)
            if step in mandated:
                pins.append(step)
                due = True
            writes += int(due)
    assert latent["fixed_pins"] == len(set(pins)) == 22
    assert latent["minimum_writes"] == writes == 112
    assert latent["minimum_pinned_bytes"] == 22 * latent["checkpoint_tensor_bytes"]
    assert latent["minimum_written_bytes"] == 112 * latent["checkpoint_tensor_bytes"]
    plan = data["curriculum"]
    assert plan["order"] == protocol.ORDER
    assert plan["expected_plain_rows"] == 247332 and plan["expected_linked_rows"] == 82444
    assert plan["releases"] == 111 and not plan["alignment_packed"]
    assert [s["end"] for s in plan["stages"]] == [8834, 10882, 11394, 11650, 11778]
    assert [s["profile"] for s in plan["stages"]] == [120, 8954, 11002, 11514, 11770]
    assert [s["positions"] for s in plan["stages"]] == [
        4631290880,
        6778774528,
        7852516352,
        8926258176,
        10000000000,
    ]
    assert [s["width"] for s in plan["stages"] if s["check_131072"]] == [65536, 262144]


def test_adamw_count_matches_allocated_tiny_tied_frozen_model():
    m = nn.Sequential(nn.Linear(5, 5), nn.Linear(5, 5))
    m[1].weight = m[0].weight
    m[1].bias.requires_grad_(False)
    m.register_buffer("persistent", torch.ones(2))
    m.register_buffer("temporary", torch.ones(7), persistent=False)
    counted = capacity.accounting(m)
    opt = train.optimizer(m, fused=False)
    m(torch.ones(2, 5)).sum().backward()
    opt.step()

    def nbytes(ts):
        return sum(x.numel() * x.element_size() for x in ts)

    actual = nbytes(v for entry in opt.state.values() for v in entry.values())
    assert counted["optimizer_bytes"] == actual
    assert counted["checkpoint_tensor_bytes"] == actual + nbytes(m.parameters()) + 8
    assert counted["with_gradients_bytes"] == (
        actual
        + nbytes(m.parameters())
        + nbytes(m.buffers())
        + nbytes(p.grad for p in m.parameters() if p.requires_grad)
    )
    assert counted["parameters"] == 35 and counted["frozen"] == 5
    assert counted["decay"] == 25 and counted["no_decay"] == 5
    assert sum(p.numel() for p in opt.param_groups[1]["params"]) == counted["decay"]


def test_matching_threshold_and_roles():
    both = {k: capacity.arm(v) for k, v in (("candidate", "21-local"), ("control", "17-lexical"))}
    both["candidate"]["model"]["parameters"] = 102
    both["control"]["model"]["parameters"] = 100
    assert capacity.pair(both)["parameter_gate"]
    both["candidate"]["model"]["parameters"] = 103
    assert not capacity.pair(both)["parameter_gate"]
    both["candidate"]["model"]["rounds"] = 1
    with pytest.raises(ValueError, match="routed loop"):
        capacity.pair(both)
    with pytest.raises(ValueError, match="unknown control"):
        capacity.kv_floor(SimpleNamespace(family="future", layers=36))


def test_variant_drift_rejected(monkeypatch):
    from campaign import matrix

    old = matrix.experiment

    def substitute(*a, **kw):
        d = old(*a, **kw)
        if kw["phase"] == "transfer":
            d["config"]["answer_weight"] = 0.10
        return d

    monkeypatch.setattr(matrix, "experiment", substitute)
    with pytest.raises(ValueError, match="objective"):
        capacity.arm("23-latent")


@pytest.mark.parametrize("family", ["dense", "sparse", "hybrid", "research"])
def test_kv_floor_matches_real_tiny_two_piece_bf16_prefill(family):
    import architecture, controls

    api = architecture if family == "research" else controls
    options = {} if family == "research" else {"family": family}
    cfg = api.preset(size="tiny", **options)
    net = api.build_model(cfg).eval()
    fixed = torch.arange(2 * 64).reshape(2, 64) % cfg.text_vocab
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        state = net.commit(fixed[:, :32])
        state = net.commit(fixed[:, 32:], state)

    def size(x):
        if hasattr(x, "chunks"):
            return sum(size(t) for t in x.chunks)
        assert x.dtype == torch.bfloat16
        return x.numel() * x.element_size()

    caches = (state,) if family == "research" else state.layers
    payload = sum(size(c.keys) + size(c.values) for c in caches)
    assert payload * 524288 * 8 == capacity.kv_floor(cfg)["batch8_bytes"] * 2 * 64
