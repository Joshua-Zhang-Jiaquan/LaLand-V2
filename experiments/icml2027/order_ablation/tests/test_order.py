import json
from pathlib import Path

import pytest
import torch

from chain_pointer.reader import read_prefix
from chain_transfer import audit, gated_training as gt, selector
from order_ablation import train, synthetic


HERE = Path(train.__file__).parent
TRAINING = "efa9bb82a9d88150e36883d979e689489581ff97a62744042451a9335af03e79"
SYNTHETIC = "a1e44ed3009a9089ac14c78c480cf2eae857cee4e476e797d49ba8fe46fa813d"


def test_omitting_age_is_exactly_symmetric_in_fitting_and_use():
    generator = torch.Generator().manual_seed(121)
    x = torch.randint(0, 5, (60,16), generator=generator).double()
    x[:,-1].remainder_(2)
    raw = x.clone()
    both = x[:,0] >= 2
    first = ~both
    a = train.fit_zero(x,both,first)
    assert a[-1].item() == 0 and torch.equal(raw,x)
    x[:, -1] = 1-x[:, -1]
    assert torch.equal(a, train.fit_zero(x,both,first))
    base = torch.arange(64).view(1,64)
    shifted = torch.cat((base[:,16:32],base[:,:16],base[:,32:]),dim=1)
    p = read_prefix(base,torch.tensor([[0,1]]))
    q = read_prefix(shifted,torch.tensor([[1,0]]))
    assert torch.equal(p.tokens,q.tokens) and torch.equal(p.visible,q.visible)
    assert torch.equal(selector.apply(p,a)[1],selector.apply(q,a)[1])


def test_directional_examples_required():
    positive = torch.ones(3,dtype=torch.bool)
    with pytest.raises(ValueError):
        train.fit_zero(torch.zeros(3,16,dtype=torch.float64),positive,~positive)


def test_published_packet_counts():
    payload = HERE / "evidence/training.json"
    previous = HERE.parent / "chain_transfer/evidence/gated-training.json"
    assert gt.hash_file(payload)==TRAINING and gt.hash_file(previous)==audit.REFERENCE
    z,y = [json.loads(p.read_bytes()) for p in (payload,previous)]
    assert z["trainer"] == gt.hash_file(train.__file__) and z["independent_additional"]
    assert z["selector_sha256"] == synthetic.ARTIFACT and z["control"] == audit.ARTIFACT
    assert z["split"] == "training" and not z["generation"]
    assert z["ridge"] == y["penalty"] == 1.e-3
    assert z["sources"] == y["sources"] == gt.code()
    assert z["training_only"].keys()==y["training_only"].keys()
    totals = {}
    for key,counts in z["training_only"].items():
        totals[key] = sum(t["gated"] for t in counts["all_queries"].values())
        for group,tasks in counts.items():
            for task,a in tasks.items():
                b = y["training_only"][key][group][task]
                for field in ("queries","both","first","either","tokens"):
                    assert a[field] == b[field]
                for side in ("first", "both"):
                    assert a[side] + a["gain_vs_"+side] - a["loss_vs_"+side] == a["gated"]
    assert totals == dict(screen=11984,early=12460,late=12508,additional=12500)


def test_published_synthetic_panel():
    path = HERE / "evidence/synthetic.json"
    assert gt.hash_file(path)==SYNTHETIC
    r = json.loads(path.read_bytes())
    assert r["control_panel_sha256"] == synthetic.PANEL and r["selector_sha256"] == synthetic.ARTIFACT
    assert all(not m["generation"] for m in r["methods"].values())
    m = r["methods"]["protected_selected"]["conditions"]
    assert m["indirect"]["counts"]["address_exact"] == 720
    assert m["stale_first"]["counts"]["address_exact"] == 688
    assert m["missing_rival"]["counts"]["full"] == 720
    assert m["missing_rival"]["counts"]["abstain"] == 0
    assert m["missing"]["counts"]["abstain"] == 720
