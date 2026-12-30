"""Compare exact greedy decoding with and without each read mechanism."""

import argparse
import json
import runpy
from pathlib import Path
from confirmation_training.binding import bind
from cycle_three import layout
from cycle_three.campaign import Recipe, design, endpoint
from iterative.local import archive_bytes

prior = runpy.run_path(str(Path(__file__).with_name("icml2027-cycle-two-interventions.py")))
four = prior["intervene"].__globals__["four"]


def intervene(model, prefix, answer, forced, seed):
    state = model.commit(prefix)
    scores = {}
    for mode, options in (
        ("live", {}),
        ("no_memory", dict(no_memory=True)),
        ("no_feedback", dict(no_feedback=True)),
        ("no_alignment", dict(no_alignment=True)),
        ("no_pointer", dict(no_copy=True)),
        ("forced", dict(force=forced)),
    ):
        tokens = four(model, state, seed, options)
        if mode == "live":
            live = tokens
        hits = tokens == answer
        scores[mode] = dict(
            exact=int(hits.all()), first=int(hits[:, 0].all()), changed=int((tokens != live).any())
        )
    return dict(bytes=archive_bytes(state), interventions=scores)


sample = bind(prior["sample"], layout=layout, probe=layout.probe, intervene=intervene)
load = bind(prior["load"], layout=layout, endpoint=endpoint)
evaluate = bind(prior["evaluate"].__wrapped__, load=load, layout=layout, sample=sample)


if __name__ == "__main__":
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--private", required=True, type=Path)
    p.add_argument("--pilot", required=True, type=Path)
    p.add_argument("--arm", required=True)
    p.add_argument("--steps", required=True, type=int)
    a = p.parse_args()
    with torch.inference_mode():
        print(
            json.dumps(
                evaluate(a.private, a.pilot, Recipe(**design(a.arm, a.steps))),
                sort_keys=True,
                indent=2,
            )
        )
