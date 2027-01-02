"""Audit and reuse the original F2 likelihoods and intact lookup gate."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from alignment_repair import run as observer
from confirmation_training import binding
from copy_path import require, run as replay, table
from donor_65.members import sha
from restart_audit import digest

from . import CUT, START, analysis, lookup, reference

HERE = Path(__file__).resolve().parent
DESIGN = "daa58afa4f86073c9c251f332c79bb2cd5ad11687e430c1d4a8f146849d2156b"
KEYED = "7a389cbb4ad5d81ad0f28232e93bcc671b04c53e7641a634f60b8f01d539769b"


def implementation():
    files = [HERE / "__init__.py", Path(__file__)]
    files += [Path(m.__file__) for m in (analysis, lookup, reference, observer, binding, table)]
    return digest([sha(p) for p in files] + [replay.code()])


def collect(prefixes, records):
    def panel(pilot, parent):
        docs = replay.panel(pilot, parent)
        prefixes.extend(doc[:START] for doc in docs)
        return docs
    # The previous private function binding observes both posting streams.
    # Retain its intact gate and keyed scores. Never use a changed four-ID gate.
    return binding.bind(observer.collect(records), panel=panel)


def run(*, keyed, **kwargs):
    require(sha(HERE/"DESIGN.md") == DESIGN and keyed == KEYED, "incorrect protocol")
    previous = table.verify(HERE.parent / "copy_path/trained-11778.json", keyed)
    for field, key in (("expected", "parent"), ("receipt", "archive"), ("source", "source")):
        require(kwargs[field] == previous[key], "different source pins")
    prefixes, records = [], []
    old = collect(prefixes, records)(stage=11778, **kwargs)
    raw = json.dumps(old, sort_keys=True, indent=2, allow_nan=False) + "\n"
    require(old == previous and sha256(raw.encode()).hexdigest() == keyed
            and len(prefixes) == len(records) == 40, "keyed replay failed")
    items = []
    for i, (observed, base, streams, openings) in enumerate(records):
        prefix, donor = prefixes[i], prefixes[i ^ 1][:CUT]
        gates = streams[0]
        require(len(prefix) == START and np.array_equal(openings[0], prefix[:CUT])
                and np.array_equal(openings[1], donor), "wrong prefix order")
        items.append(analysis.score(prefix, donor, observed, base, gates))
    stats = analysis.summarize(items, old)
    require(stats["activity"]["all"]["eligible"] == 8390, "mismatched misses")
    return dict(version="backoff-state-v1", design=DESIGN, implementation=implementation(),
                parent=keyed, step=11778, arm="F2", positions=10**10, seed=42,
                split="development", population="constructed", select=False,
                width=524288, opening=CUT, pairs=20, targets=10240, numpy=np.__version__, **stats)


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    for name in ("pilot", "private", "first", "second"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("expected", "receipt", "source", "keyed"):
        parser.add_argument("--" + name, required=True)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2, sort_keys=True, allow_nan=False))
