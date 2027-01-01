"""Order, source commitments and scoring for the generated plain P2 fit."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from equality_probe import binding, design

SOURCE = "0acc0cd1cf34889f40eebfc0f6b2df784bb34a27bb6b392b44fa47d75a951049"
PUBLIC = "2827792843bd9872afb74029e14b6ff00f64bc0f401a0195486b967bc580ee5c"
HERE = Path(__file__).resolve().parent
SPLITS = {
    "fit": slice(0, 768),
    "short": slice(768, 864),
    "long": slice(864, 960),
    "binding": slice(960, 1152),
}
SCHEMA = {
    "raw": ("<f4", (1152, 2, 16, 16)),
    "pooled": ("<f4", (1152, 2, 16)),
    "bits": ("|u1", (1152, 2)),
    "labels": ("|u1", (1152,)),
}
UPSTREAM = (
    "equality_probe/result.json",
    "equality_probe/design.py",
    "equality_probe/binding.py",
    "equality_probe/run.py",
    "equality_probe/summary.py",
    "edit_signal/run.py",
    "page_comparison/reader.py",
    "confirmation_training/binding.py",
    "state_loop/model.py",
    "cycle_two/model.py",
    "cycle_two/reader.py",
    "cycle_three/model.py",
    "iterative/reader.py",
    "iterative/local.py",
    "controls/attention.py",
    "architecture/network.py",
    "architecture/memory.py",
    "architecture/routing.py",
    "architecture/decoder.py",
    "architecture/archive.py",
    "architecture/lexical.py",
    "architecture/refinement.py",
    "../hl-block200/model.py",
)
UPSTREAM_SHA256 = "04142ce6a9e5ceb16d4ef9bdd79ac16bcacd066c448d2e7b8e661916694dd0e2"


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def source_hash(root, names):
    h = sha256()
    for name in names:
        h.update(name.encode("ascii") + b"\0" + sha256((root / name).read_bytes()).digest())
    return h.hexdigest()


def identity():
    """Require the published plain fit and both original synthetic inventories."""
    raw = (HERE.parent / "equality_probe/result.json").read_bytes()
    need(sha256(raw).hexdigest() == PUBLIC, "changed public P2 report")
    public = json.loads(raw)
    p2 = public["training"]["P2"]
    need(
        p2["sha256"] == SOURCE
        and p2["misses"] == 0
        and public["updates"] == design.UPDATES == 192
        and public["seed"] == design.ROOT == 42
        and public["design"] == design.inventory()
        and public["secondary"] == binding.inventory()
        and source_hash(HERE.parent, UPSTREAM) == UPSTREAM_SHA256,
        "changed P2 sources or populations",
    )
    return dict(
        version="frozen-pairs-v1",
        arm="P2",
        seed=design.ROOT,
        updates=design.UPDATES,
        source=SOURCE,
        report=PUBLIC,
        upstream=UPSTREAM_SHA256,
        capture=source_hash(HERE, ("__init__.py", "protocol.py", "capture.py")),
        generated=public["design"],
        binding=public["secondary"],
        parameters=public["parameters"],
        torch=public["torch"],
        before=public["before"],
        after=p2["final_state"],
        order="00,01,10,11",
        pages="native",
        slot=0,
        splits={k: [s.start, s.stop] for k, s in SPLITS.items()},
    )


@dataclass(frozen=True, slots=True)
class Case:
    split: str
    group: int
    query: int | None
    q: design.Quartet
    pages: tuple


def cases():
    """Use step order, then length-major family order, then layout-major query order."""
    for i in range(design.UPDATES):
        yield Case("fit", i, None, design.quartet(True, i, 640), design.PAGES)
    for split, length in zip(("short", "long"), design.LENGTHS, strict=True):
        for i in range(design.FAMILIES):
            yield Case(split, i, None, design.quartet(False, i, length), design.PAGES)
    for i in range(binding.LAYOUTS):
        for j, item in enumerate(binding.panel(i)):
            yield Case("binding", i, j, item.q, item.pages)


def score(case, selected):
    """Decode labels only after detached features have been computed in native pair order."""
    need(len(selected) == 4, "incomplete quartet")
    bits, labels = [], []
    for i, (row, pages) in enumerate(zip(case.q.rows, selected, strict=True)):
        end = len(row) - 32
        need(
            len(pages) == 2
            and len(set(pages)) == 2
            and all(type(p) is int and 0 <= p < end // 16 - 1 for p in pages)
            and tuple(sorted(pages)) == case.pages,
            "missing, repeated or wrong selected pages",
        )
        # The selector may return the values in either order. Score them in that same order.
        keys = [row[16 * p : 16 * p + 8] for p in pages]
        query = [row[end - 16 : end - 8], row[end - 8 : end]]
        need(len(set(keys)) == 2 and set(keys) == set(query), "selected keys differ from query")
        pair = tuple(row[16 * p + 15] - 80 for p in pages)
        if case.split == "binding":
            canonical = tuple(pair[keys.index(k)] for k in query)
        else:
            canonical = tuple(pair[pages.index(p)] for p in case.pages)
        same = int(pair[0] == pair[1])
        need(
            canonical == divmod(i, 2) and design.LABELS[i] == 90 + same,
            "wrong canonical row or label",
        )
        bits.append(pair)
        labels.append(same)
    return bits, labels
