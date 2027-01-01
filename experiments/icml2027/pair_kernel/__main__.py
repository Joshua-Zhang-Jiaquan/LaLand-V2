"""One generated-only comparison against witnessed lexical readouts. Standard library only."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from equality_probe import binding, design
from pair_access import need
from pair_probability import Head, SLOTS, Work as PriorWork

from . import MODES, Scalar, Work
from .capture import capture, compare_views, views
from .layout import transfer
from .stats import score, screen

DESIGN = "90d070648434422d09821f42441c98fb2600de2a402b48e79236877ee94dd880"
PARENT = "537c617fbb048aa9b9e805e5bec7b4cef566f001ec65b7a3c7545414a0ab93f8"


def load(protocol, parent):
    here = Path(__file__).parent
    raw = (here.parent/"pair_probability"/"result.json").read_bytes()
    need(sha256(raw).hexdigest() == PARENT == parent and
         sha256((here/"DESIGN.md").read_bytes()).hexdigest() == DESIGN == protocol,
         "unregistered hashes")
    data = json.loads(raw)
    need(data["two"] == design.inventory() and data["four"] == binding.inventory()
         and design.ROOT == 42,
         "different generator")
    return data


def two(fitting, length):
    families = 192 if fitting else 24
    return capture([[(design.quartet(fitting, i, length), design.PAGES)] for i in range(families)],
                   four=False)


def fit(panel, prior):
    need(design.LABELS == (91, 90, 90, 91), "training labels")
    heads = {m: Head(m) for m in SLOTS} | {m: Scalar(m) for m in MODES}
    work = {m: Work() if m in MODES else PriorWork() for m in heads}
    for (quartet,) in panel.groups:
        for m, head in heads.items():
            head.update(quartet, design.LABELS, work[m])
    fits = {}
    for m, h in heads.items():
        need(h.steps == 192 and work[m].rows == 768, "fitting budget")
        scalar = m in MODES
        n = 1 if scalar else len(h.weights)
        fits[m] = dict(updates=h.steps, fitted_coordinates=n, scalars=96*(1+n),
                       digest=h.digest(), work=work[m].report() if scalar else work[m].report(m))
    need(all(prior[k] == panel.metadata[k] for k in ("rows", "inventory", "both_pages"))
         and all(prior["heads"][m] == fits[m] for m in SLOTS), "parent fitting drift")
    return heads, dict(panel.metadata, fits=len(fits), heads=fits)


def matched(heads, layouts, prior=None):
    panels, fingerprints = {}, {}
    selections = views(layouts)
    audit = compare_views(selections)
    for key, view in selections.items():
        p = prior[key] if prior is not None else None
        panels[key], fingerprints[key] = score(heads, view, four=True, prior=p)
    need(all(fingerprints[k] == fingerprints["fresh"] for k in ("common", "split", "unseen")),
         "invariant logits changed")
    return panels, audit


def run(protocol, parent):
    old = load(protocol, parent)
    heads, fitting = fit(two(True, 640), old["fitting"])
    earlier = old["panels"]
    old_layouts, new_layouts = transfer()
    reused, original_audit = matched(heads, old_layouts, earlier)
    for length in (640, 1280):
        key = str(length)
        reused[key], _ = score(heads, two(False, length), four=False, prior=earlier[key])
    paired = capture([[(x.q, x.pages) for x in binding.panel(i)] for i in range(12)], four=True)
    reused["binding"], _ = score(heads, paired, four=True, prior=earlier["binding"])
    replica, replica_audit = matched(heads, new_layouts)
    need(reused.keys() == earlier.keys() and all(h.digest() == fitting["heads"][m]["digest"]
         for m, h in heads.items()), "panel coverage or refitting")
    total = fitting["rows"] + sum(p["rows"] for panels in (reused, replica) for p in panels.values())
    need(total == 3072, "coverage")
    decisions = dict(reused=screen(reused), replica=screen(replica))
    decisions["joint"] = all(v["recovered"] for v in decisions.values())
    return dict(version="pair-kernel-v1", design=protocol, parent=parent, seed=42, generated=True,
                select=False, training_credit=0, primary="replica", direct=total,
                fitting=fitting, reused=reused, replica=replica, decisions=decisions,
                displacement=dict(reused=original_audit, replica=replica_audit))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--design", required=True)
    parser.add_argument("--parent", required=True)
    options = parser.parse_args()
    print(json.dumps(run(options.design, options.parent), indent=2, sort_keys=True, allow_nan=False))
