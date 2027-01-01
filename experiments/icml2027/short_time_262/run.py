"""Opt-in calibrated CPU benchmark. Use the historical reader in a fresh process."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np
import torch

from aligned_span import stats
from boundary_snapshot import signature
from restart_audit import file_hash
from confirmation_training.binding import bind
from distant_sums.reader import load
from prepared_time.run import emit
from reader_cost import fixture, stamp
from read_time_131 import verify_fixture
from suffix_cache.oracle import _scan
from . import CONFIG, HEADER, INPUTS, ORDERS, PREFIX, STEP, WIDTH, admission, check, digest, files
from .session import readers
from .verify import validate_audit, verify


def generated(label):
    """Draw from the original stream without consuming model RNG or reading a corpus."""
    check(label in INPUTS, "unknown input")
    if label == "repeat":
        x, y = bind(fixture, PREFIX=PREFIX)()
        value = bind(verify_fixture, PREFIX=PREFIX, WIDTH=WIDTH)(x, y)
        check(PREFIX - 48 > WIDTH // 2, "match no longer remote")
    else:
        rng = np.random.Generator(np.random.PCG64(42))
        z = rng.integers(16, 8192, size=PREFIX + 64)
        check(not any(_scan(z[:i]) for i in range(PREFIX, len(z))), "unexpected match")
        x, y = z[:PREFIX].tolist(), z[PREFIX:].tolist()
        value = digest([x, y])
    check(value == INPUTS[label], "generated request changed")
    return x, y


def authenticate(root, checkpoint, boundary, chain):
    """Recheck the five gate decisions and payload. Never open the development corpus."""
    from short_reader_262 import neural

    pins = admission(checkpoint, boundary, chain)
    check(file_hash(Path(neural.__file__).with_name("DESIGN.md")) == neural.DESIGN,
          "reader design changed")
    # The eligibility adapter also checks the two archived development reports.
    # Only the identity and receipt fields survive this call.
    meta = neural._records(root, boundary, chain)[0]
    check(
        meta["primary"] == pins["primary"] and meta["extra"] == pins["probe_131072"]
        and meta["registration"] == HEADER["registration"] and meta["checkpoint"] == checkpoint
        and meta["boundary"] == boundary and meta["chain"] == chain
        and all(meta["identity"][k] == HEADER[k] for k in ("arm", "cycle", "seed", "step", "positions")),
        "wrong gate receipts or reader",
    )
    path = root / "results" / "iterative-v4-f2-s42" / f"step-{STEP:06d}.pt"
    initial = signature(path)
    net, identity = load(path, checkpoint, WIDTH)
    check(identity == meta["identity"] and not net.training, "wrong weights")

    def unchanged():
        check(signature(path) == initial, "mapped checkpoint changed during measurement")

    unchanged()
    return net, pins, meta["decisions"], unchanged


def summarize(trials):
    """Use the historical phase definitions. The offline verifier instead uses raw stamps."""
    aggregate = bind(stats.aggregate, PAIRS=("LS", "SL"))
    report = {}
    for clock in stats.CLOCKS:
        table = {k: [] for k in CONFIG}
        for pair in trials[1:]:
            for row in pair:
                table[row["path"]].append(stats.split(row[clock]))
        parts = aggregate(table)
        savings = {}
        for part, stats_sl in parts["ratios"]["SL"].items():
            values = [100 * (1 - v) for v in stats_sl["values"]]
            savings[part] = dict(values=values, median=median(values),
                                 minimum=min(values), maximum=max(values))
        report[clock] = dict(median_ns=parts["median_ns"],
                             long_over_short=parts["ratios"]["LS"], short_savings_pct=savings)
    return report


def run(root, checkpoint, boundary, chain):
    check(torch.get_num_threads() == torch.get_num_interop_threads() == 1
          and torch.get_default_device().type == "cpu", "single-thread CPU required")
    sources = files()
    net, pins, decisions, unchanged = authenticate(root, checkpoint, boundary, chain)
    api = readers()
    audit = {}
    for label in INPUTS:
        x, y = generated(label)
        audit[label] = {}
        for key in CONFIG:
            audit[label][key] = api.compare(net, key, x, y, label == "repeat")
            emit("verified", label, key)
        check(digest([x, y]) == INPUTS[label], "changed input")
    unchanged()
    expected = validate_audit(audit)
    x, y = generated("repeat")
    origin = stamp()
    rows = []
    for j, order in enumerate(ORDERS):
        rows.append([])
        for key in order:
            row = api.timed(net, key, x, y, origin)
            check(digest(row["result"]) == digest(expected[key]), "timed decision or work changed")
            rows[-1].append(row)
            emit("timed", j, key)
    check(digest([x, y]) == INPUTS["repeat"], "timing changed input")
    runtime = dict(python=sys.version.split()[0], numpy=np.__version__, torch=str(torch.__version__),
                   cpu_capability=torch.backends.cpu.get_cpu_capability())
    data = dict(**HEADER, pins=pins, decisions=decisions, runtime=runtime, files=sources,
                audit=audit, trials=rows, report=summarize(rows))
    verify(data, checkpoint, boundary, chain)
    unchanged()
    return data


if __name__ == "__main__":
    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("--root", required=True, type=Path)
    for name in ("checkpoint", "boundary", "chain"):
        cli.add_argument("--" + name, required=True)
    args = cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(json.dumps(run(**vars(args)), sort_keys=True, allow_nan=False, indent=2))
