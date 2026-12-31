"""One-process generated CPU audit of cycle-four outer checkpoint replay."""

from contextlib import contextmanager
from dataclasses import asdict
import gc
import json
from pathlib import Path
from types import MethodType
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import _disable_current_modes

import stream_c4
from confirmation_training.binding import bind
from controls import attention
from stream_c4 import audit as base
from stream_cast.candidate import require
from stream_cast.replay import adam, exact, gradients

from .model import make, observe, row_scope

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "stream_outer/__init__.py": "df9c4c334c0a22fbcfe96dc1f122cd369c0298f9a077eaa1997f5ee58c94c1fd",
    "stream_outer/geometry.py": "301b6335a96950870db447deb7b1aa4543f79672b64cbcef15dd0604f6b0402b",
    "stream_outer/model.py": "1c5a1af88b43315f143fb10bdf0cfc8cb45b7827205d778d0b549b0a81d67cb6",
    "stream_c4/__init__.py": "f93511bc22df369b87fec1c7326d473ec2c843db08cbb9567c930dc064d9627a",
    "stream_c4/audit.py": "6fbf6002ab6296d80bb9dd70e86ae298954d1c181b5d36850908624926d32edc",
    "stream_c4/work.json": "aa1dafa4a8fb71cbd63661c21fccd7afc047eb58ad6196026a72b0514d52de49",
}
CUTS = [0, 64, 128, 192]


@contextmanager
def _measure(net, recorder):
    # Exclude only CausalBias construction as in stream_c4.audit.trace_scope.
    # Bind this one synthetic mixer's methods without changing any module global.
    def bias(m, n):
        with _disable_current_modes():
            return attention.causal_lower_right(m, n)

    mixer = net.encoder[0]
    sdpa = bind(attention.sdpa, causal_lower_right=bias)
    banded = bind(attention.banded, sdpa=sdpa)
    forward = bind(type(mixer).forward, banded=banded)
    with patch.object(mixer, "forward", MethodType(forward, mixer)), recorder:
        yield


@contextmanager
def _entries(net):
    if hasattr(net, "_study"):
        with observe(net) as events:
            yield events
    else:
        # Independently count real segment entries on the original control.
        original = net._segment
        visits = [[], []]

        def segment(*args):
            visits[int(net._lease.forward_done)].append(args[5])
            return original(*args)

        with patch.object(net, "_segment", segment):
            yield visits


def _visits(control, events, direct):
    groups = CUTS[::2]
    require(
        events.groups == groups
        and events.forward == events.registered == control[0] == CUTS
        and sorted(events.backward) == CUTS
        and not events._inside,
        "unexpected segment or group entries",
    )
    if direct:
        require(
            not (events.group_replay or events.nested or events.rebuilt),
            "outer replay survived bypass",
        )
    else:
        require(
            sorted(events.group_replay) == groups
            and set(groups) <= set(events.nested) <= set(events.rebuilt) <= set(CUTS)
            and len(events.nested) == len(set(events.nested))
            and len(events.rebuilt) == len(set(events.rebuilt))
            and sorted(control[1]) == sorted(events.nested + events.backward),
            "nested replay disagrees with original segment entries",
        )
    return {k: len(v) for k, v in vars(events).items() if not k.startswith("_")}


def _machine(arm, mode, bypass=None):
    torch.default_generator.manual_seed(42)
    net = stream_c4.make(arm, mode) if bypass is None else make(arm, mode, bypass=bypass)
    require(net.cfg == base.model.preset(arm, "tiny"), "unexpected reader config")
    return net.train(), base.optimizer(net, False)


def _same(control, candidate, step):
    exact(control[0].state_dict(), candidate[0].state_dict(), "model")
    exact(adam(*control, step), adam(*candidate, step), "AdamW and parameter groups")


def _restart(source, arm, mode, bypass):
    # Reuse the original in-memory weights-only round trip and strict loading.
    load = bind(base.restore, machine=lambda a, m: _machine(a, m, bypass))
    restored = load(*source, arm, mode)
    _same(source, restored, 1)
    return restored


def _update(pair, ids, step, group, sparse):
    net, opt = pair
    answers = torch.zeros_like(ids)
    if sparse:
        answers[:, 124:132] = 1
        answers[:, -3:] = 1
    seed = 41 + step
    args = base.corruption(ids, answers, seed, decoder="ar")
    targets = [int(x.sum()) for x in args[-1].flatten().split(64)]
    require(targets == ([0, 4, 4, 3] if sparse else [64] * 4), "unexpected AR targets")
    opt.zero_grad(set_to_none=True)
    recorder = base.Audit(net)
    with _entries(net) as visits, row_scope(net) as lease, _measure(net, recorder):
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            stats = net(ids, *args, segment=64, group=group, seeds=[seed])
            loss = stats[0].sum() / sum(targets)
        recorder.backward = True
        loss.backward()
    require(
        net._lease is None
        and getattr(net, "_trace", None) is None
        and recorder.calls == [1, 0]
        and lease.backward == lease.casts == 1,
        "unexpected row lifetime or conversion",
    )
    raw = {k: g.clone() for k, g in gradients(net).items() if g is not None}
    norm = torch.nn.utils.clip_grad_norm_(
        net.parameters(), 1.0, error_if_nonfinite=True, foreach=False
    )
    opt.step()
    tensors = dict(
        stats={str(i): v.detach() for i, v in enumerate(stats)},
        objective={"ce": loss.detach(), "norm": norm},
        gradients=raw,
        clipped={k: g for k, g in gradients(net).items() if g is not None},
        **base.snapshot(net, opt),
    )
    work = dict(
        conversions=recorder.calls,
        forward=dict(recorder.ops[0]),
        backward=dict(recorder.ops[1]),
        lease=asdict(lease),
    )
    return tensors, work, visits, targets


def _paired(control, branches, row, step, group, sparse):
    require(
        (group == 4 and step == 1 and not branches)
        or (group == 2 and [b[0]._study[3] for b in branches] == [False, True]),
        "incomplete paired comparison",
    )
    values, work, visits, targets = _update(control, row, step, group, sparse)
    result = dict(
        group=group,
        targets=targets,
        digests={k: base.signature(v) for k, v in values.items()},
        control=work,
        control_segment_entries=list(map(len, visits)),
    )
    if group == 4:
        require(visits[0] == sorted(visits[1]) == CUTS, "unexpected single-group work")
        return result
    for direct, branch in zip((False, True), branches, strict=True):
        observed, measured, entries, active = _update(branch, row, step, group, sparse)
        exact(values, observed, "statistics, gradients, clipping and update")
        _same(control, branch, step)
        require(active == targets and measured["forward"] == work["forward"], "forward drift")
        counts = _visits(visits, entries, direct)
        if direct:
            result["bypass"] = measured
            result["bypass_entries"] = counts
            result["matrix_saved"] = work["backward"]["matrix"] - measured["backward"]["matrix"]
        else:
            require(measured == work, "nested observation changed work")
            result["nested_entries"] = counts
    return result


def trajectory(arm, mode, first_group, archive):
    """An uninterrupted control and two privately observed restart paths."""
    require(first_group in (2, 4) and mode in ("cast", "both"), "unknown trajectory")
    control = _machine(arm, mode)
    initial = base.signature(control[0].state_dict())
    branches = []
    if first_group == 2:
        branches = [_machine(arm, mode, direct) for direct in (False, True)]
        for branch in branches:
            exact(control[0].state_dict(), branch[0].state_dict(), "initial state")
    first, second = base.rows()
    one = _paired(control, branches, first, 1, first_group, False)
    sources = branches or (control, control)
    branches = [
        _restart(source, arm, mode, direct)
        for source, direct in zip(sources, (False, True), strict=True)
    ]
    del sources
    two = _paired(control, branches, second, 2, 2, first_group == 4)
    # This is an independent cross-environment comparison. Record any drift
    # explicitly. Every local pair and restore above must agree byte for byte.
    published = next(r for r in archive if (r["arm"], r["group"]) == (arm, first_group))
    for i, record in enumerate((one, two) if first_group == 2 else (one,)):
        expected = published["variants"][mode][i]
        record["archive_match"] = dict(
            work=expected["counts"] == record["control"],
            initial=published["initial"] == initial,
            **{
                k: record["digests"][k] == v["digest"]
                for k, v in expected["categories"].items()
            },
        )
    return dict(arm=arm, mode=mode, initial=initial, steps=[one, two])


def main():
    require(
        torch.get_num_threads() == 1 and torch.get_default_device().type == "cpu",
        "use a single CPU thread",
    )
    torch.use_deterministic_algorithms(True)
    for name, digest in PINS.items():
        require(base.sha(ROOT / name) == digest, "changed fixture " + name)
    archive = json.loads((ROOT / "stream_c4/work.json").read_text())
    runs = []
    for arm in base.model.ARMS:
        for mode in ("cast", "both"):
            for group in (2, 4):
                runs.append(trajectory(arm, mode, group, archive["studies"]))
                gc.collect()
    report = dict(
        scope="generated-tiny-cpu-bf16",
        torch=str(torch.__version__),
        archive_torch=archive["torch"],
        sources={**PINS, "stream_outer/audit.py": base.sha(Path(__file__))},
        segment=64,
        width=256,
        seeds=[42, 43],
        runs=runs,
    )
    print(json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
