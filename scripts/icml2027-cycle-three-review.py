"""Check the third cycle against the original receipts, replay and hardware criteria."""

import argparse
import json
import runpy
from pathlib import Path
from confirmation_training.binding import bind
from cycle_three import layout
from cycle_three.campaign import VERSION, Recipe, design, endpoint, identity

prior = runpy.run_path(str(Path(__file__).with_name("icml2027-cycle-two-review.py")))
charge = bind(prior["charge"], Recipe=Recipe, VERSION=VERSION)
review = bind(
    prior["review"],
    Recipe=Recipe,
    design=design,
    endpoint=endpoint,
    identity=identity,
    layout=layout,
    charge=charge,
)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--private", type=Path, required=True)
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--commit", required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("arms", nargs="+")
    a = p.parse_args()
    print(
        json.dumps(
            review(a.private, a.pilot, a.commit, a.steps, a.arms),
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
    )
