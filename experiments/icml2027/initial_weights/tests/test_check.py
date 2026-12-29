import json
from pathlib import Path
from itertools import combinations

from analysis_dev import screens
from campaign import matrix
from data import sha
from evaluation.long_context import digest
from initial_weights import check
from training import config


def test_contrast_shapes_and_identity():
    a = dict(a=([1],"v"), b=([2],"w"), c=([1],"x"))
    b = dict(a=([1],"v"), b=([1],"w"), c=([1],"y"), d=([1],"nothing"))
    assert check.contrast(a,b) == dict(common=2, changed=1, identical=False,
                                        first_unpaired=1,second_unpaired=2)
    assert check.contrast(a,a)["identical"]


def test_report_and_launch_recipe_identities():
    path = Path(check.__file__).with_name("cpu.json")
    assert sha(path)=="0ae71f6fc7b75d0aa57bd6574da607680c4bb1f7e300cade92a9c526c47a389f"
    r = json.loads(path.read_bytes())
    assert not r["trained"] and r["device"]=="cpu" and r["seed"]==42
    assert r["source"] == screens.TRAINERS["research"] == config.identity("research")
    assert r["observer"] == sha(Path(check.__file__))
    assert set(r["arms"])==set(check.ARMS)
    for label,arch in matrix.catalog("17-lexical").items():
        if label[:2] not in check.ARMS:
            continue
        spec=matrix.experiment(label,arch,screens.SUBJECT)
        recipe=config.Recipe(**spec["config"]).fixed()
        assert r["arms"][label[:2]]["recipe"] == digest(recipe)
    for group in (("17","25","27","29"), ("21","26","28","30","31","32")):
        for a,b in combinations(group,2):
            assert r["arms"][a]["fingerprint"] == r["arms"][b]["fingerprint"]
    for a,b in check.PAIRS:
        data = r["comparisons"][a+"_"+b]
        assert data["identical"] == (r["arms"][a]["fingerprint"]==r["arms"][b]["fingerprint"])
        assert data["common"]+data["first_unpaired"]==r["arms"][a]["tensors"]
        assert data["common"]+data["second_unpaired"]==r["arms"][b]["tensors"]
