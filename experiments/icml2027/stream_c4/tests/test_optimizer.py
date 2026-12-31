from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cycle_four import campaign, model
from stream_c4 import MODES
from stream_c4 import optimizer as o, optimizer_plan as plan

HERE = Path(o.__file__).parent


def packet():
    result = []
    for i in range(2048):
        linked = i % 16 in (0, 3, 8, 13)
        result.append(
            {
                "task": "link" if linked else "plain",
                "answers": [(0, 11)] if linked else [],
            }
        )
    return result


def test_offsets_and_schedule():
    assert [o.indices(s) for s in (8955, 8962, 8963, 9074)] == [
        (8835, 1920),
        (8835, 2032),
        (8963, 0),
        (8963, 1776),
    ]
    for s in (True, 8954, 9075, 8999.0):
        with pytest.raises(ValueError):
            o.indices(s)
    r = campaign.Recipe(**campaign.design("F2", 10882))
    packets = {p: packet() for p in (8835, 8963)}
    layout = plan.layout_summary(packets, r)
    assert layout["timed"]["linked_labels"] == 4400
    assert layout["timed"]["positions"] == 104857600
    assert layout["timed"]["rank_updates_by_linked_rows"] == {
        "0": 500,
        "1": 200,
        "2": 100,
    }
    assert layout["warmup"]["positions"] == 20971520
    assert layout["warmup"]["steps"] == [8955, 8974]
    assert layout["timed"]["steps"] == [8975, 9074]
    shifted = deepcopy(packets)
    shifted[8963][1776]["answers"] = [(0, 10)]
    layout2 = plan.layout_summary(shifted, r)
    assert layout2["timed"]["digest"] != layout["timed"]["digest"]
    assert layout2["warmup"] == layout["warmup"]
    shifted[8963][1776]["task"] = "plain"
    with pytest.raises(ValueError):
        plan.layout_summary(shifted, r)
    with pytest.raises(ValueError):
        plan.shape(8963, 8962, packet())
    with pytest.raises(ValueError):
        plan.shape(8835, 8962, packet()[:-1])


def test_public_receipts():
    from donor_65.members import read

    cpu = read(
        HERE / "optimizer_cpu.json",
        "415f65ae875315c0ca41d9f402be986171b3d20f9850d531e86aee75f80f027a",
    )
    schedule = read(
        HERE / "optimizer_plan.json",
        "b69f415d2cc933eb61a6e895ac11708c3fca8d7929e67545be02eeb5677d7594",
    )
    assert (
        cpu["split"] == "generated"
        and cpu["ranks"] == 2
        and cpu["invocations_per_rank"] == 60
    )
    assert set(cpu["results"]) == set(campaign.ROSTER)
    for r in cpu["results"].values():
        assert r["restart_verified"] and set(r["methods"]) == set(MODES)
        assert all(v["matched"] for v in r["methods"].values())
        assert r["methods"]["cast"]["casts"] == r["methods"]["both"]["casts"] == 8
        assert (
            r["methods"]["cast"]["replays"]
            == 2 * r["methods"]["both"]["replays"]
            == 304
        )
        assert all(0 < g < 1 for g in r["gradient_norms"])
    assert schedule["binding"] == plan.windows.TICKET
    assert schedule["arm"] == "F2" and schedule["split"] == "training"
    t = schedule["schedule"]["timed"]
    assert t["linked_labels"] == 25090 and t["plain_labels"] == 78643200
    assert sum(t["rank_updates_by_linked_rows"].values()) == 100 * 8


def test_production_and_generated_do_not_mix(monkeypatch):
    monkeypatch.setattr(o.train.dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(o.train.dist, "get_rank", lambda: 5)
    r = campaign.Recipe(**campaign.design("F2", 10882))
    net = SimpleNamespace(cfg=model.preset("F2", "200m"))
    args = [8955, 65536, 16, torch.device("cuda:5"), 1920, net, r, False]
    o.binding(*args)
    for i, bad in (
        (0, 8961),
        (1, 16384),
        (2, 8),
        (3, torch.device("cuda:2")),
        (3, torch.device("cpu")),
        (4, 0),
        (5, SimpleNamespace(cfg=model.preset("F2", "tiny"))),
        (6, campaign.Recipe(**campaign.design("H2", 10882))),
        (7, True),
    ):
        mutated = args.copy()
        mutated[i] = bad
        with pytest.raises(ValueError):
            o.binding(*mutated)
    with pytest.raises(ValueError):
        o.ScopedUpdate("both", generated=True, proof=False)
    with pytest.raises(ValueError):
        o.ScopedUpdate("unregistered")


def test_typed_gradient_guards():
    net = torch.nn.Linear(3, 4)
    with pytest.raises(ValueError):
        o.gradient_digest(net)
    net(torch.ones(1, 3)).sum().backward()
    h = o.gradient_digest(net)
    net.weight.grad[0, 0] += 1
    assert o.gradient_digest(net) != h
    net.weight.grad[0, 0] = float("nan")
    with pytest.raises(ValueError):
        o.gradient_digest(net)
