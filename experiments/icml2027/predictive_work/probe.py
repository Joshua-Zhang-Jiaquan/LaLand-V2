"""Count mm and bmm in tiny generated CPU histories with exact derivative checks."""

from contextlib import nullcontext
import json

import torch

from architecture import build_model, extract_teacher, preset
from state_device import Candidate, row_scope
from state_joint.audit import fixture, settings
from state_loop import model
from stream_cast.replay import gradients, exact
from stream_c4.audit import Audit
from stream_outer.audit import _measure
from training import objective

from . import ARMS, row, _check


def observed(arm, sample, n, target, native):
    cpu = torch.device("cpu")
    request = Candidate(arm=arm, size="tiny", width=288, device=cpu, mode="cpu_mirror")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        net = model.make(arm, "tiny") if native else request.make()
    inputs = objective.inputs if native else request.inputs
    tensors, linked, seeds = inputs(sample, 0, [n], 2, cpu, settings(arm))
    weights = tensors[-1] if native else tensors[-1].row.weight
    labels = [(int(piece.numel()), int((piece > 0).sum())) for piece in weights.flatten().split(64)]
    pred = row(arm, labels, tiny=True, native=native)
    observer = Audit(net)
    with (nullcontext() if native else row_scope(net)), _measure(net, observer):
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            values = net(*tensors, teacher=target, group=2, segment=64, seeds=seeds)
            loss = values[0].sum()/sum(k for _, k in labels) + .01*values[3].sum()
        observer.backward = True
        loss.backward()
    actual = [z["matrix"] for z in observer.ops]
    expected = [pred["forward"], sum(pred[k] for k in ("derivative", "inner", "outer", "segment"))]
    if actual != expected:
        raise ValueError((arm, n, native, labels, actual, expected))
    return dict(labels=sum(k for _, k in labels), forward=actual[0], backward=actual[1],
                linked=bool(linked.item())), ([x.detach() for x in values], gradients(net))


def probe():
    _check(torch.get_num_threads() == 1)
    sample, targets = fixture(2)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(173)
        teacher = build_model(preset("tiny")).eval().requires_grad_(False)
    recorder = Audit(teacher)
    with recorder:
        extracted = extract_teacher(teacher, sample.ids)
    exact(extracted, targets, "teacher extraction")
    teacher_prediction = row("D2", [(64, 64)]*4 + [(32, 32)], tiny=True)["teacher"]
    if recorder.ops[0]["matrix"] != teacher_prediction * len(extracted):
        raise ValueError(("teacher", recorder.ops[0]["matrix"], teacher_prediction, len(extracted)))
    result = dict(teacher_per_row=teacher_prediction, student={})
    for arm in ARMS:
        cells = {}
        for n in (0, 1):
            native, ref = observed(arm, sample, n, targets[n:n+1], True)
            candidate, got = observed(arm, sample, n, targets[n:n+1], False)
            exact(ref, got, "candidate outputs and gradients")
            _check(native["linked"] == candidate["linked"] == (n == 0))
            cells["linked" if n == 0 else "plain"] = dict(native=native, candidate=candidate)
        result["student"][arm] = cells
    return result


if __name__ == "__main__":
    print(json.dumps(probe(), indent=2, sort_keys=True))
