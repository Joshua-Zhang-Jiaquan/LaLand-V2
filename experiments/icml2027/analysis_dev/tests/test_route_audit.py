from copy import deepcopy
import pytest

from analysis_dev.route_audit import ANCHORS, bind


def test_three_results_match_their_own_training_endpoints():
    inputs, screens, results = {}, {}, []
    for n, label in enumerate(ANCHORS):
        arm = f"s{label}-s42"
        endpoint = dict(step=512, positions=268435456)
        h = f"{n:064x}"
        inputs[f"results/{arm}/step-000512.pt"] = h
        screens[label] = dict(**endpoint, recipe=dict(id=arm), checkpoint=h)
        results.append(dict(split="development", checkpoint=dict(**endpoint, arm=arm, sha256=h)))
    bind(results, screens, inputs)
    for candidate in [results[:2], list(reversed(results))]:
        with pytest.raises(ValueError):
            bind(candidate, screens, inputs)
    for k, v in [("step", 128), ("positions", 0), ("sha256", "f" * 64), ("arm", "new")]:
        bad = deepcopy(results)
        bad[0]["checkpoint"][k] = v
        with pytest.raises(ValueError):
            bind(bad, screens, inputs)
    bad = deepcopy(results)
    bad[-1]["split"] = "other"
    with pytest.raises(ValueError):
        bind(bad, screens, inputs)
