"""Authenticate and reproduce earlier scores in a callback on the same verified inputs."""

from argparse import ArgumentParser
from math import fsum
from pathlib import Path
import sys
from types import CodeType, FunctionType

import numpy as np

from confirmation_training.binding import bind
from passage_read import run as earlier
from short_report_262 import require

from . import header, previous, wire
from .observe import ARMS, replay
from .report import summarize
from .verify import validate


def aggregate(rows, h):
    targets = h["targets"]
    require(len(rows) * 256 == targets and len({r["index_bytes"] for r in rows}) == 1,
            "missing or inconsistent histories")
    work, checks, parts = {}, {}, {}
    for k in ARMS:
        histories = [r["work"][k] for r in rows]
        work[k] = {name: sum(z[name] for z in histories)
                   for name in ("reads", "hits", "votes", "blocks", "atoms")}
        work[k].update(stopped=sum(int(z["reads"] < 256) for z in histories),
                       value_tokens=128 * work[k]["blocks"])
        checks[k] = {name: max(r["checks"][k][name] for r in rows)
                     for name in ("maximum", "peak")}
    for group in ("present", "absent"):
        values = [r["parts"][group] for r in rows]
        parts[group] = dict(count=sum(v["count"] for v in values),
                            reads=sum(v["reads"] for v in values),
                            contribution=fsum(v["gain"] for v in values) / targets)
    old = previous(h["panel"])["evidence"]["work"]
    guard = work["guard"]
    efficient = (4 * guard["reads"] <= 3 * targets
                 and 4 * guard["value_tokens"] <= 3 * 128 * old["blocks"])
    return dict(work=work, checks=checks, parts=parts, efficient=efficient,
                index_bytes=rows[0]["index_bytes"], peak_mass=max(r["peak_mass"] for r in rows),
                mean_mass=fsum(r["mass"] for r in rows) / targets)


def _capture(fn, replay_once):
    # The lookup occurs inside the callback, so it is absent from the
    # outer code's direct global dependencies. Verify both layers.
    expected = {earlier.ordinary: "checked", earlier.packed: "record"}
    sites = [c.co_name for c in fn.__code__.co_consts
             if isinstance(c, CodeType) and "replay" in c.co_names]
    require(fn in expected and sites == [expected[fn]] and fn.__closure__ is None
            and fn.__globals__["replay"] is earlier.replay, "wrong replay hook")
    return FunctionType(fn.__code__, {**fn.__globals__, "replay": replay_once}, fn.__name__)


def run(panel, **kwargs):
    h = header(panel)
    require(h["numpy"] == np.__version__, "wrong NumPy")
    history, losses = [], []

    def paired(*args):
        previous_scores = earlier.replay(*args)
        scores = replay(*args)
        history.append(scores)
        combined = dict(scores["losses"])
        for name in ("read", "flat"):
            combined[name] = previous_scores["losses"][name]
        losses.append(combined)
        return previous_scores

    # Both branches call replay on the authenticated inputs before reduction.
    # Preserve the original reduction and verify all its output bytes.
    old_run = bind(earlier.run, ordinary=_capture(earlier.ordinary, paired),
                   packed=_capture(earlier.packed, paired))
    records = []

    def gather(scope, rows):
        require(scope == panel and not records, "wrong panel or duplicate replay")
        records.extend({k: r[k] for k in ("safe", "native", "recent")} for r in rows)
        return earlier.estimate(scope, rows)

    old = bind(old_run, estimate=gather)(panel, **kwargs)
    previous(panel, old)
    require(len(history) == len(records) == len(losses) == 2 * h["pairs"], "incomplete replay")
    all_scores = [dict(row, **new) for row, new in zip(records, losses, strict=True)]
    result = dict(source=h, comparison=summarize(panel, all_scores),
                  evidence=aggregate(history, h))
    validate(result)
    require(header(panel) == h, "source drift")
    return result


if __name__ == "__main__":
    cli = ArgumentParser(allow_abbrev=False, description=__doc__)
    sub = cli.add_subparsers(dest="panel", required=True)
    for name, paths, anchors in (
        ("ordinary", ("pilot", "root", "private", "endpoint", "shared", "primary", "base"),
         ("receipt",)),
        ("packed", ("pilot", "private", "first", "second"),
         ("expected", "receipt", "source", "keyed")),
    ):
        parser = sub.add_parser(name, allow_abbrev=False)
        for key in paths:
            parser.add_argument("--" + key, type=Path, required=True)
        for key in anchors:
            parser.add_argument("--" + key, required=True)
    sys.stdout.buffer.write(wire(run(**vars(cli.parse_args()))))
