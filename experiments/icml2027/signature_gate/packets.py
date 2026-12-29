"""Fixed training-only roles and packed-row overlap checks. Reuse the released prefix reader."""

from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import sys

from .core import LENGTHS, require

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
INVENTORY = "95c95f3f4a1bb0d51bc80003aeb97b322ff332e2a5c004cbc882ebc51bfc6659"
DESIGN = "169810d7b797d0f1f2fda7535448b3495ff9bbf7aeaf1bc3166bfffedf06d069"
PREVIOUS = "7a65a9233dfe341d8f2cd19c18da933057c5e78898b1970b7b33b2d06f44d48b"
FILES = {"__init__.py", "__main__.py", "core.py", "summary.py", "packets.py", "trial.py"}
ROLES = {
    "fit": ("part-01025", "ac5e3fbb7e709496c1dbf3f73aab309bdde47629eecdfe8f08b8e86c8ee3e76f"),
    "cal": ("part-03329", "ac56592e3543c8f05b879645bc6a90d166d69e7cbc0c792ef909e2f5ef0d11de"),
    "out": ("part-06401", "cf86c6924cf5e015305c40b24d4f88a14bff2befd85a892c5bb89d1ef459521e"),
}
FIELDS = ("row", "doc", "hash", "prefix")


def public(path, pin):
    require(path.resolve() == path and path.is_file(), "invalid public input")
    val = path.read_bytes()
    require(sha256(val).hexdigest() == pin, "wrong public commitment")
    return val


def approved_inventory():
    inventory = json.loads(public(ROOT / "results/hl-block200/inventory.json", INVENTORY))
    design = public(HERE / "DESIGN.md", DESIGN).decode()
    rows = inventory["verified"]
    require(
        len(rows) == len({x["release"] for x in rows}) == 111
        and len(ROLES) == len(set(ROLES.values())) == 3,
        "unrecognized inventory",
    )
    for name, pin in ROLES.values():
        matches = [r for r in rows if r["start"] == int(name[-5:])]
        require(
            len(matches) == 1
            and matches[0]["release"] == pin
            and matches[0]["positions"] == 4096 * 16384
            and name in design
            and pin in design,
            "wrong training role",
        )


def label_total(role):
    require(role in ("fit", "out"), "only scored linked roles")
    records = json.loads(public(ROOT / "results/hl-block200/inventory.json", INVENTORY))["verified"]
    entries = [x for x in records if x["release"] == ROLES[role][1]]
    require(len(entries) == 1 and type(entries[0]["labels"]) is int, "wrong label total")
    return entries[0]["labels"]


def identity(fit):
    approved_inventory()
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and not fit.torch.cuda.is_initialized()
        and fit.ROOT == HERE.parent / "copy_calibration"
        and fit.torch.get_num_threads() == 1,
        "single-thread CPU only",
    )
    historical = json.loads(
        public(ROOT / "results/icml2027/screens/copy-calibration-training.json", PREVIOUS)
    )
    require(fit.identity() == historical["provenance"], "different frozen selector or software")
    sources = {f.name: fit.sha(f) for f in HERE.glob("*.py") if f.resolve() == f}
    require(set(sources) == FILES, "unexpected source files")
    for key, module in tuple(sys.modules.items()):
        if (
            key.split(".")[0] == "signature_gate"
            and "tests" not in key.split(".")
            and module is not None
        ):
            path = Path(module.__file__).resolve()
            require(path.parent == HERE and path.name in FILES, "mixed package")
    return dict(
        protocol="protected-signature-training-v1",
        source=fit.digest(sources),
        design=DESIGN,
        inventory=INVENTORY,
        reader_software=PREVIOUS,
        training={k: v[1] for k, v in ROLES.items()},
    )


def packet(role):
    require(role in ROLES, "unreviewed role")
    name, pin = ROLES[role]
    return name, role, pin


def load(root, role, fit):
    name, _, pin = packet(role)
    src = fit.source
    spec = src._manifest(root, name, pin)
    require(
        spec["dev"] is None and spec["tokenizer"] == fit.data.TOKENIZER,
        "different split or vocabulary",
    )
    folder = root / name
    rows = json.loads(src._verified(folder / "rows.json", spec["rows"]))
    require(
        len(rows) == 4096 and Counter(d["task"] for d in rows) == spec["tasks"],
        "different training rows",
    )
    tokens = src._tokens(folder / "tokens.u32", spec["tokens"])
    return rows, tokens


def inventory_rows(root, role, fit):
    rows, tokens = load(root, role, fit)
    sets = {k: set() for k in FIELDS}
    for row, ids in zip(rows, tokens, strict=True):
        require(
            row["members"] and int(ids.max()) < 248070 and sha256(ids).hexdigest() == row["hash"],
            "wrong token range or row hash",
        )
        sets["row"].add(row["hash"])
        for m in row["members"]:
            for k in FIELDS[1:]:
                value = m[k]
                require(type(value) is str and value, "missing source identity")
                sets[k].add(value)
    require(len(sets["row"]) == 4096, "duplicate packed rows")
    return sets


def overlap(groups):
    require(
        tuple(groups) in (("fit", "cal"), ("fit", "cal", "out")), "wrong training inventory order"
    )
    counts = {k: {t: len(x[t]) for t in FIELDS} for k, x in groups.items()}
    pairs = {}
    for a, b in combinations(groups, 2):
        common = {t: len(groups[a][t] & groups[b][t]) for t in FIELDS}
        require(not any(common.values()), "training roles share rows or source members")
        pairs[a + "_vs_" + b] = common
    return dict(distinct=counts, shared=pairs)


def audit(root, fit, *, frozen):
    require(type(frozen) is bool, "must establish fit status")
    roles = ("fit", "cal", "out") if frozen else ("fit", "cal")
    return overlap({k: inventory_rows(root, k, fit) for k in roles})


def ordinary(root, role, fit):
    """One length on FIT. Otherwise the same eight blocks at both widths per row."""
    rows, tokens = load(root, role, fit)
    seen = 0
    items = []
    sizes = (16384,) if role == "fit" else LENGTHS
    for row, ids in zip(rows, tokens, strict=True):
        if row["task"] != "plain":
            continue
        require(not row["answers"] and not row["annotations"], "nonempty ordinary labels")
        for n in sizes:
            feed, _ = fit.mix.language_pairs(ids[-n:])
            require(len(feed) == 8, "wrong aligned suffix")
            items.extend(feed)
        seen += 1
        if seen % 16 == 0:
            yield items
            items = []
    require(seen == 3072 and not items, "missing ordinary document")


def linked(root, role, fit):
    require(role in ("fit", "out"), "CAL is ordinary only")
    yield from fit.prior.packets(root, packet(role))
