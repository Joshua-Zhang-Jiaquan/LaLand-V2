"""Measure matched edit contrasts, with no gradient updates inside observation."""

from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

import torch
from torch.nn import functional as F

from equality_probe import run as base
from equality_probe.design import LABELS, PAGES, FAMILIES, quartet
from equality_probe.summary import read
from iterative.reader import flatten_heads
from page_comparison.reader import build
from edit_contrast.run import fit as modified

PROTOCOL = "cda71e4752c219d02c92242fa39ed57fe1e5ff51992c0c3d376ff2d8fda56372"
CONDITIONS = ("plain", "product", "scaled")


def split(x):
    """Order 00, 01, 10, 11. Root mean squares average over features."""
    base.need(x.size(0) == 4 and x.numel() and torch.isfinite(x).all(), "expected a quartet")
    data = x.double().reshape(4, -1)
    a, b, c, d = data.unbind()
    dc = (a + b + c + d) / 4
    one = (c + d - a - b) / 4
    two = (b + d - a - c) / 4
    both = (a + d - b - c) / 4
    main = one.square().mean() + two.square().mean()
    joint = both.square().mean()
    energy = data.square().mean()
    torch.testing.assert_close(dc.square().mean() + main + joint, energy, rtol=1e-12, atol=1e-24)
    return dict(total=energy.sqrt().item(), main=main.sqrt().item(), joint=joint.sqrt().item(),
                main_ratio=(main/energy).sqrt().item() if energy else None,
                joint_ratio=(joint/energy).sqrt().item() if energy else None)


@torch.no_grad()
def capture(net, q, product):
    """Read the final block, restore canonical edit order, and verify against normal inference."""
    net.eval()
    ref, hits = base.predict(net, q, "intact")
    order = torch.tensor(q.order)
    restore = order.argsort()
    blocks = torch.tensor([list(q.rows[i]) for i in q.order], dtype=torch.long).view(4, -1, 32)
    rot = net.rotation(blocks)
    exact, velocity, condition, correction = [], [], [], []

    def cell(_layer, args, output):
        condition.append(args[1])
        velocity.append(output)

    with ExitStack() as stack:
        def observe(module, action):
            stack.callback(module.register_forward_hook(action).remove)
        observe(net.refiner.exact, lambda _, args, __: exact.append(args[0]))
        observe(net.refiner.cells[0], cell)
        observe(net.refiner.output, lambda _, __, out: correction.append(out))
        plan, bank, pages, _, _ = net.prepare(
            blocks, rot, training_labels=False, diagnostics={"no_copy": True}, seeds=q.noise,
        )
        base.need(len(bank) == 5, "copy enabled")
        h = net.denoise(blocks, None, rot, plan, bank)[0]
        logits = net.score_slots(h, bank, (slice(None), -1, 0), copy=False)[restore]
    chosen, idx = pages[:, -1].sort(-1)
    base.need(all(hits) and chosen.eq(torch.tensor(PAGES)).all(), "different pages")
    base.need(torch.equal(ref, logits) and len(correction) == 1 and len(exact) == 1+int(product)
              and len(velocity) == len(condition) == 2 and torch.equal(*condition),
              "different prediction, observations or conditions")
    raw = flatten_heads(bank[2][:, -1:, :, 16:])[:, 0].unflatten(1, (2, 16))
    ordered = raw[torch.arange(4)[:, None], idx][restore]
    values = dict(historical=ordered, edited=ordered[:, :, -1])
    for name, x in (("exact", exact[0]), ("condition", condition[0]),
                    ("velocity1", velocity[0]), ("velocity2", velocity[1]),
                    ("correction", correction[0]), ("plan", plan), ("hidden", h)):
        values[name] = x[restore, -1, 0]
    if product:
        values["comparison"] = exact[1][restore, -1, 0]
    margin = logits[:, 91] - logits[:, 90]
    values.update(logits=logits, margin=margin)
    oriented = margin.double() * torch.tensor([1., -1., -1., 1.])
    desc = dict(joint_sign=oriented.mean().item(), spread=margin.double().std(correction=0).item(),
                strict=int((oriented > 0).all()))
    stats = dict(digest=q.digest(), margin=margin.tolist(), greedy=logits.argmax(-1).tolist(),
                 nll=F.cross_entropy(logits, torch.tensor(LABELS), reduction="none").tolist(),
                 hits=hits)
    return {k: split(x) for k, x in values.items()}, desc, stats


def panel(net, product, raw=None):
    records, outcome = [], []
    for i in range(FAMILIES):
        q = quartet(False, i, 640)
        x, y, stats = capture(net, q, product)
        if raw is not None:
            prior, = (r for r in raw if r["family"] == i and r["length"] == 640
                      and r["mode"] == "intact")
            base.need(all(prior[k] == v for k, v in stats.items()), "score replay failed")
        records.append(x)
        outcome.append(y)
    def center(xs):
        return None if None in xs else median(xs)
    return dict(
        median={k: {f: center([r[k][f] for r in records]) for f in obs}
                for k, obs in records[0].items()},
        signed=median(x["joint_sign"] for x in outcome),
        spread=median(x["spread"] for x in outcome),
        strict=sum(x["strict"] for x in outcome),
    )

def replay(name, score_file, expected):
    base.need(name in CONDITIONS and torch.get_num_threads() == 1
              and not torch.cuda.is_initialized(), "generated single-thread CPU replay only")
    base.need(sha256(Path(__file__).with_name("DESIGN.md").read_bytes()).hexdigest() == PROTOCOL,
              "changed measurement")
    torch.use_deterministic_algorithms(True)
    raw = read(score_file, expected)
    base.need(raw["arm"] == "P2" and raw["seed"] == 42 and raw["generated"] == base.EXPECTED
              and raw["torch"] == str(torch.__version__), "unexpected fit")
    product = name != "plain"
    base.need(raw.get("operation", raw.get("reader", "plain")) == ("product" if product else "plain")
              and raw.get("variant") == ("scaled" if name == "scaled" else None),
              "condition mismatch")
    net = build("P2", "product") if product else base.model_for("P2")
    base.need(base.signature(net) == raw["before"], "changed start")
    initial = panel(net, product)
    emit = lambda message: print(message, file=sys.stderr, flush=True)
    info = (modified(net, emit, variant="scaled") if name == "scaled" else base.fit(net, emit))
    base.need(info == raw["training"] and len(info["losses"]) == 192
              and base.signature(net) == raw["after"], "fit diverged")
    final = panel(net, product, raw["records"])
    base.need(base.signature(net) == raw["after"], "score changed weights")
    return dict(version="two-edit-signal-v1", condition=name, protocol=PROTOCOL,
                start=raw["before"], end=raw["after"], source=expected, families=FAMILIES,
                initial=initial, final=final)


if __name__ == "__main__":
    from argparse import ArgumentParser
    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("--fit", choices=CONDITIONS, required=True)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    args = cli.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(replay(args.fit, args.source, args.sha256), sort_keys=True,
                     indent=2, allow_nan=False))
