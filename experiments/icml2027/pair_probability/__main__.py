"""One registered CPU fit per head, then frozen generated development panels."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path

from equality_probe import binding, design
from pair_access.lookup import checked

from . import Head, SLOTS, Work, need
from .layout import VARIANTS, variants
from .stats import panel

DESIGN = "aa1d8b5dd5e923ef778bf6c9fb09e6c9c9e25a38c75c0efb158644d0090c651d"
TWO = "4a592027b12fae72442f73ba41776cc41f10a64aea326925b099619145e1b72b"
FOUR = "5c121a4e348c0025d2f1daddb9742a572fa6518de235e2b91522731b551b3c9f"


class Capture:
    """Keep selection independent of labels, target addresses and generator offsets."""

    def __init__(self):
        self.addresses = []
        self.witness = sha256()
        self.hits = self.audits = 0

    def quartet(self, q, expected, audit, *, fitting=False):
        need(sorted(q.order) == list(range(4)) and len(q.rows) == 4
             and all(len(r)-32 in design.LENGTHS and max(r[:-32]) <= (81 if fitting else 83)
                     for r in q.rows)
             and len({r[-48:-32] for r in q.rows}) == 1, "unexpected generated inputs")
        selected = checked(tuple(q.rows[i][:-32] for i in q.order), audit=audit)
        aligned = [None] * 4
        for i, item in zip(q.order, selected, strict=True):
            aligned[i] = item
        for addr, _ in aligned:
            self.addresses.append(addr)
            self.hits += tuple(sorted(addr)) == expected
        self.audits += int(audit)
        self.witness.update(bytes.fromhex(q.digest()))
        return tuple(pages for _, pages in aligned)

    def layout(self, questions, audit):
        need(len(questions) == 4, "four questions")
        group = []
        for k, question in enumerate(questions):
            need(question.row_index == tuple(ab ^ k for ab in range(4))
                 and all(question.q.rows[ab ^ k][:-48] == questions[0].q.rows[ab][:-48]
                         for ab in range(4)), "archive mismatch")
            group.append(self.quartet(question.q, question.pages, audit))
        return group

    def report(self):
        return dict(rows=len(self.addresses), both_pages=self.hits, audited_quartets=self.audits,
                    inventory=self.witness.hexdigest())


def verify_moves(views, fingerprints):
    for name in ("common", "split"):
        need(views[name].addresses == views["fresh"].addresses, "selection changed")
        for mode in (("add", "aligned", "cross") if name == "common" else ("add", "cross")):
            need(fingerprints[name][mode] == fingerprints["fresh"][mode], "logits changed")


def run():
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "hide accelerators for CPU study")
    need(sha256(Path(__file__).with_name("DESIGN.md").read_bytes()).hexdigest() == DESIGN
         and design.inventory() == TWO and binding.inventory() == FOUR
         and design.ROOT == 42 and design.LABELS == (91, 90, 90, 91)
         and (design.UPDATES, design.LENGTHS, design.FAMILIES, binding.LAYOUTS)
         == (192, (640, 1280), 24, 12), "unexpected design or panel")
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    fit = Capture()
    heads = {m: Head(m) for m in SLOTS}
    work = {m: Work() for m in heads}
    for i in range(design.UPDATES):
        rows = fit.quartet(design.quartet(True, i, 640), design.PAGES, i == 0, fitting=True)
        for m, head in heads.items():
            head.update(rows, design.LABELS, work[m])
    fits = {}
    for m, head in heads.items():
        need(head.steps == 192 and work[m].rows == 768, "fitting budget")
        fits[m] = dict(updates=head.steps, fitted_coordinates=len(head.weights),
                       scalars=96 * (1 + len(head.weights)), digest=head.digest(),
                       work=work[m].report(m))

    panels, fingerprints = {}, {}

    def score(name, capture, groups, four):
        scores, fingerprints[name] = panel(heads, groups, four=four)
        need(all(x["rows"] == len(capture.addresses) for x in scores["scores"].values()),
             "incomplete scoring")
        panels[name] = dict(capture.report(), **scores)

    for length in design.LENGTHS:
        capture = Capture()
        groups = [(capture.quartet(design.quartet(False, i, length), design.PAGES, i == 0),)
                  for i in range(design.FAMILIES)]
        score(str(length), capture, groups, False)
    original = Capture()
    layouts = [original.layout(binding.panel(i), i == 0) for i in range(binding.LAYOUTS)]
    score("binding", original, layouts, True)

    views = {name: Capture() for name in VARIANTS}
    grouped = {name: [] for name in views}
    for i in range(binding.LAYOUTS):
        for name, questions in variants(i).items():
            grouped[name].append(views[name].layout(questions, i == 0))
    for name, view in views.items():
        score(name, view, grouped[name], True)
    verify_moves(views, fingerprints)
    direct = len(fit.addresses) + sum(p["rows"] for p in panels.values())
    audits = fit.audits + sum(p["audited_quartets"] for p in panels.values())
    need((direct, audits) == (2112, 27) and
         all(h.digest() == fits[m]["digest"] for m, h in heads.items()), "incomplete or refitted")
    return dict(version="pair-probability-v1", design=DESIGN, two=TWO, four=FOUR,
                seed=design.ROOT, torch=str(torch.__version__), generated=True,
                select=False, training_credit=0, primary="binding.add_minus_aligned",
                checks=dict(direct=direct, audited_quartets=audits, moves_verified=True),
                fitting=dict(fit.report(), fits=len(fits), heads=fits), panels=panels)


if __name__ == "__main__":
    ArgumentParser(allow_abbrev=False, description=__doc__).parse_args()
    print(json.dumps(run(), sort_keys=True, indent=2, allow_nan=False))
