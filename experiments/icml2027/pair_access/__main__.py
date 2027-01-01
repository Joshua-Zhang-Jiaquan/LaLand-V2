"""Generated CPU access diagnostic. Only the lexical selector needs PyTorch."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path

from equality_probe import binding, design
from . import MODES, fit, need
from .lookup import checked
from .stats import summarize

DESIGN = "7f17b1de35de840f60be3baab7fe42e171bba9290ab7271145bcc923fe38517c"
TWO = "4a592027b12fae72442f73ba41776cc41f10a64aea326925b099619145e1b72b"
FOUR = "5c121a4e348c0025d2f1daddb9742a572fa6518de235e2b91522731b551b3c9f"
# Mask after fitting. The shared-offset fits and the shift are separate fits.
MASKS = {"pair_drop_first": ("pair", 1), "pair_drop_second": ("pair", 0),
         "pair_drop_both": ("pair", None), "add_drop_first": ("add", 1),
         "add_drop_second": ("add", 0)}


def capture(q, expected, audit):
    need(sorted(q.order) == list(range(4)) and len(q.rows) == 4
         and all(len(r) >= 64 and len(r) % 32 == 0 for r in q.rows),
         "unexpected generated ordering or geometry")
    selected = checked(tuple(q.rows[i][:-32] for i in q.order), audit=audit)
    aligned = [None] * 4
    hits = 0
    for i, (addresses, pages) in zip(q.order, selected, strict=True):
        aligned[i] = pages
        hits += tuple(sorted(addresses)) == expected
    return tuple(aligned), hits


def query(heads, method, pages):
    if method in MASKS:
        method, keep = MASKS[method]
        pages = tuple(p if j == keep else None for j, p in enumerate(pages))
    return heads[method](pages)


def report(heads, groups, hits, *, four):
    out = {}
    for method in (*MODES, *MASKS):
        logits = [[[query(heads, method, p) for p in question] for question in layout]
                  for layout in groups]
        out[method] = summarize(logits, binding=four)
    return dict(rows=out["pair"]["rows"], both_pages=hits, scores=out)


def run():
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "hide accelerators for this CPU study")
    need(sha256(Path(__file__).with_name("DESIGN.md").read_bytes()).hexdigest() == DESIGN
         and design.inventory() == TWO and binding.inventory() == FOUR
         and design.ROOT == 42 and design.LABELS == (91, 90, 90, 91)
         and (design.UPDATES, design.LENGTHS, design.FAMILIES, binding.LAYOUTS)
         == (192, (640, 1280), 24, 12), "unexpected design or panel")
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    examples, train_hits = [], 0
    for i in range(design.UPDATES):
        pages, hits = capture(design.quartet(True, i, 640), design.PAGES, i == 0)
        examples.extend(zip(pages, design.LABELS, strict=True))
        train_hits += hits
    heads = {mode: fit(mode, examples) for mode in MODES}
    panels = {}
    for length in design.LENGTHS:
        groups, total = [], 0
        for i in range(design.FAMILIES):
            pages, hits = capture(design.quartet(False, i, length), design.PAGES, i == 0)
            total += hits
            groups.append((pages,))
        panels[str(length)] = report(heads, groups, total, four=False)
    groups, total = [], 0
    for i in range(binding.LAYOUTS):
        layout = []
        questions = binding.panel(i)
        for k, question in enumerate(questions):
            need(question.row_index == tuple(ab ^ k for ab in range(4))
                 and all(question.q.rows[ab ^ k][:-48] == questions[0].q.rows[ab][:-48]
                         for ab in range(4)), "archive mismatch")
            pages, hits = capture(question.q, question.pages, i == 0)
            total += hits
            layout.append(pages)
        groups.append(layout)
    panels["binding"] = report(heads, groups, total, four=True)
    checks = dict(direct=len(examples) + sum(p["rows"] for p in panels.values()),
                  audited_quartets=1 + len(design.LENGTHS) + len(questions))
    need(checks == dict(direct=1152, audited_quartets=7), "incomplete panel")
    return dict(version="pair-access-v1", design=DESIGN, two=TWO, four=FOUR, torch=str(torch.__version__),
                seed=design.ROOT, generated=True, select=False, training_credit=0,
                checks=checks,
                fitting=dict(rows=len(examples), both_pages=train_hits,
                             coordinates={m: len(h.counts) for m, h in heads.items()}),
                panels=panels)


if __name__ == "__main__":
    ArgumentParser(allow_abbrev=False, description=__doc__).parse_args()
    print(json.dumps(run(), sort_keys=True, indent=2, allow_nan=False))
