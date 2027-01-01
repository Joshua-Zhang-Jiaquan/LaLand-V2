"""Reproduce the pinned F2 copy-path aggregate before evaluating any repairs."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from confirmation_training import binding
from copy_path import analysis as parent, require, run as replay, table
from donor_65.members import sha
from restart_audit import digest

from . import CUT, analysis, reference

HERE = Path(__file__).resolve().parent
DESIGN = "48d79404d37cf450dddc7840db49a514c94ae9c7114e95f1abd87dca6e5e8172"
KEYED = "7a389cbb4ad5d81ad0f28232e93bcc671b04c53e7641a634f60b8f01d539769b"


def implementation():
    files = [HERE / "__init__.py", Path(__file__)]
    files += [Path(m.__file__) for m in (analysis, reference, binding, table)]
    return digest([sha(p) for p in files] + [replay.code()])


def collect(records):
    """Retain only the two observed lookup streams, openings, suffix and intact B.

    Bind copies of functions to a private observer. Both prefix scans and the
    entire reference calculation run as originally published.
    """
    def capture(ids, partner, neural, step):
        seen = []
        def retain(seq):
            if not seen:
                require(seq is ids, "intact lookup required first")
            else:
                require(len(seen) == 1 and np.array_equal(seq[:CUT], partner[:CUT])
                        and np.array_equal(seq[CUT:], ids[CUT:]), "wrong exchange")
            result = parent.index._rows(seq)
            seen.append(result)
            return result

        probe = SimpleNamespace(_rows=retain, _posterior=parent.index._posterior)
        original = binding.bind(parent.score, index=probe)(ids, partner, neural, step)
        require(step == 11778 and len(seen) == 2, "wrong parent trajectory")
        keyed = original[0][parent.NAMES.index("keyed")].copy()
        records.append((tuple(ids[-256:].tolist()), keyed, tuple(seen),
                        (ids[:CUT], partner[:CUT])))
        return original

    view = SimpleNamespace(SCOPE=parent.SCOPE, score=capture, aggregate=parent.aggregate)
    return binding.bind(replay.run, analysis=view)


def run(*, keyed, **kwargs):
    require(sha(HERE / "DESIGN.md") == DESIGN and keyed == KEYED, "unapproved protocol")
    previous = table.verify(HERE.parent / "copy_path/trained-11778.json", keyed)
    for field, key in (("expected", "parent"), ("receipt", "archive"), ("source", "source")):
        require(kwargs[field] == previous[key], "different source pins")
    records = []
    old = collect(records)(stage=11778, **kwargs)
    raw = json.dumps(old, sort_keys=True, indent=2, allow_nan=False) + "\n"
    require(old == previous and sha256(raw.encode()).hexdigest() == keyed
            and len(records) == 40, "keyed replay failed")
    items = [analysis.score(*record) for record in records]
    return dict(version="alignment-repair-v1", design=DESIGN, implementation=implementation(),
                parent=keyed, step=11778, arm="F2", positions=10**10, seed=42,
                split="development", population="constructed", select=False,
                width=524288, opening=CUT, pairs=20, targets=10240, numpy=np.__version__,
                **analysis.summarize(items, old))


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    for name in ("pilot", "private", "first", "second"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("expected", "receipt", "source", "keyed"):
        parser.add_argument("--" + name, required=True)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2, sort_keys=True, allow_nan=False))
