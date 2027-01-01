"""Fit with the original optimizer and inference functions on generated IDs only."""

from argparse import ArgumentParser
from functools import partial
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from confirmation_training.binding import bind
from equality_probe import run as base
from equality_probe.binding import panel, LAYOUTS
from equality_probe.design import LABELS, UPDATES
from page_comparison.reader import build
from page_comparison.run import additional
from .loss import VARIANTS, contrast

DESIGN = "d4abbdae38f4d1d10cd62fc316ba8a6c32898747c8800ecc173c9b5fbd7a03db"
READERS = ("plain", "product")


def fit(model, emit, *, variant):
    """Change only the loss. Preserve the unmodified reader and every optimizer call."""
    logs = []

    def objective(z, labels):
        ce = F.cross_entropy(z, labels)
        extra, info = contrast(z, labels, variant)
        logs.append(dict(ce=ce.detach().item(), **info))
        return ce + 0.1 * extra

    train = bind(base.fit, F=SimpleNamespace(cross_entropy=objective))
    info = train(model, emit)
    base.need(len(logs) == UPDATES and len(info["losses"]) == UPDATES, "training length")
    info["total"] = info["losses"]
    info["losses"] = [r["ce"] for r in logs]
    info["contrast"] = logs
    return info


@torch.no_grad()
def feedback_off(model):
    """Extra four-record control for plain P2. The Product helper also tests this."""
    rows = []
    model.eval()
    for i in range(LAYOUTS):
        for t in panel(i):
            z, hits = base.predict(model, t.q, "no_feedback", expected=t.pages)
            rows.append(dict(digest=t.q.digest(), mode="no_feedback", hits=hits,
                             nll=F.cross_entropy(z, torch.tensor(LABELS), reduction="none").tolist(),
                             margin=(z[:, 91] - z[:, 90]).tolist(), greedy=z.argmax(-1).tolist()))
    return rows


def run(arm, reader, variant, emit):
    data = Path(__file__).with_name("DESIGN.md").read_bytes()
    base.need(hashlib.sha256(data).hexdigest() == DESIGN, "objective registration")
    base.need(arm in ("P1", "P2") and reader in READERS and variant in VARIANTS, "recipe")
    create = partial(build, operation=reader) if reader == "product" else base.model_for
    controls = []

    def audit(model, log):
        result = base.binding_check(model, log)
        if reader == "product":
            controls.extend(additional(model, arm))
        elif arm == "P2":
            controls.extend(feedback_off(model))
        return result

    worker = bind(base.run, model_for=create, fit=partial(fit, variant=variant), binding_check=audit)
    return dict(worker(arm, emit), reader=reader, variant=variant, extra=controls, design=DESIGN)


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("--arm", choices=("P1", "P2"), required=True)
    parser.add_argument("--reader", choices=READERS, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = run(**vars(args), emit=lambda line: print(args.arm, args.reader, args.variant,
                                                     line, file=sys.stderr, flush=True))
    print(json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")))
