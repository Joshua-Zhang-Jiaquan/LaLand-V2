"""Controlled signed values and previously locked generated K/V stress cases."""

import argparse
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path

import torch

from confirmation_training.binding import bind
from mass_replay import stress
from mass_replay.reader import Adaptive
from positive_tile import TiledPrefix

from .reader import Guarded


LEVELS = (0, 8, 12, 16, 20, 22, 24, 26, 30)
CUTS = ((8,), (2, 6), (4, 4), (2, 2, 2, 2))
LAYOUTS = ("removed", "opposed", "retained")
HERE = Path(__file__).resolve().parent
DESIGN = "bf4698d8dbf61fa1c422bbfc73a6bf55a53612a3b9bf4584535daa1392fcc13e"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def environment():
    require(sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() == DESIGN, "different design")
    require(
        __debug__
        and torch.get_num_threads() == 1
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and not torch.cuda.is_initialized(),
        "single CPU thread",
    )


def inputs(kind, exponent, sign):
    require(kind in LAYOUTS and exponent in LEVELS and sign in (-1, 1), "unknown construction")
    keys = torch.zeros(1, 8, 1, 16, 2)
    v = torch.ones_like(keys)
    if kind == "retained":
        v[:, 1] = sign * 2.0**exponent
        v[:, 3] = -sign * 2.0**exponent
    else:
        v[:, 0] = sign * 2.0**exponent
        if kind == "opposed":
            v[:, 4] = -sign * 2.0**exponent
    chosen = torch.full((1, 4, 2), -1, dtype=torch.long)
    chosen[:, -1] = torch.tensor([0, 4])
    return keys, v, chosen


@torch.no_grad()
def signed(kind, exponent, sign, cuts):
    require(cuts in CUTS, "unregistered cuts")
    k, v, ids = inputs(kind, exponent, sign)
    # At zero key and width two each token contributes exactly one half.
    # Direct FP64 sum retains only pages 1, 2 and 3. Neither selection,
    # recency nor future pages enter the sum.
    value = float(v[0, 1:4, 0, :, 0].double().sum() / 2)
    mass = 24.0
    require(value == (8.0 if kind == "retained" else 24.0), "FP64 control")
    old, new = Adaptive(), Guarded()
    tree = TiledPrefix(mode="batch")
    start = 0
    for count in cuts:
        end = start + count
        a = k[:, start:end]
        b = v[:, start:end]
        pair = ids[:, start // 2 : end // 2]
        x = old.step(a, b, pair)
        y = new.step(a, b, pair)
        tree = tree.append(a, b)
        require(
            all(torch.equal(l, r) for l, r in zip(x[1:], y[1:], strict=True)), "exact path changed"
        )
        start = end
    require(start == 8, "cut length")
    positive = tree.read(torch.tensor([6]), ids[:, -1:]).state
    methods = dict(mass=x[0], guard=y[0], positive=positive)
    measured = {}
    for name, state in methods.items():
        last = state[0, -1, 0]
        require(
            torch.isfinite(last).all().item() and (last[:, -1] == mass).all().item(),
            "mass or finiteness",
        )
        z = last[0, 0]
        require((last[:, :-1] == z).all().item(), "asymmetry")
        measured[name] = float(z)
    flags = [bool(r[0, -1]) for r in new.last]
    require(old.repairs == 0 and new.repairs == int(any(flags)), "unexpected prefix alarm")
    require(measured["guard"] == measured["positive" if any(flags) else "mass"], "decision")
    return dict(
        kind=kind,
        exponent=exponent,
        sign=sign,
        cuts=list(cuts),
        target=value,
        denominator=mass,
        flags=flags,
        values=measured,
    )


class _Probe(stress._Last):
    def __init__(self):
        self.reader = Guarded()


def audit():
    environment()
    raw = (Path(stress.__file__).resolve().parent / "evidence" / "stress.json").read_bytes()
    pin = sha256(raw).hexdigest()
    require(
        pin == "29b75d271bc07a5751aef678f0be06101069a8380e1834484ea08a57aec7a13e", "mass reference"
    )
    # Keep the original one-query audit. Only substitute the reader used in its
    # native-memory bridge. The old counterexample is checked separately below.
    panel = bind(stress.audit, _Last=_Probe)()
    history = json.loads(raw)
    for a, b in zip(history["cases"], panel["cases"], strict=True):
        require(
            all(a[k] == b[k] for k in ("case", "policy", "seeds", "native", "batch")),
            "changed benchmark",
        )
    examples = [signed(*case) for case in product(LAYOUTS, LEVELS, (-1, 1), CUTS)]
    require(len(examples) == 216, "cohort size")
    return dict(
        generated=True,
        device="cpu",
        approved=False,
        design=DESIGN,
        reference=pin,
        torch=str(torch.__version__),
        examples=examples,
        cases=panel["cases"],
    )


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--out", required=True, type=Path)
    dest = parser.parse_args().out
    require(
        dest.is_absolute() and not dest.exists() and not dest.is_symlink(),
        "fresh absolute destination",
    )
    data = audit()
    with dest.open("x") as f:
        json.dump(data, f, allow_nan=False, sort_keys=True, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
