"""Authenticated synthetic input order and independent, post-capture label checks."""

from hashlib import sha256
import json
from pathlib import Path

from equality_probe.design import LABELS
from frozen_pairs.protocol import identity as reader_identity
from frozen_pairs.protocol import need, source_hash
from pair_access.lookup import direct
from pair_kernel.layout import VARIANTS, transfer

HERE = Path(__file__).resolve().parent
NAMESPACES = ("reused", "replica")
VIEWS = ("fresh", "common", "split", "unseen", "distractors")
DESIGN = "bb752bc1cff537818911d0034d8dbb9f9e2eb4550ae5a5816c41e621de46fac4"
READER = "b1f29168915842e09891e4e074be36cf7a28056ab54672e4bcdc0274cc506d99"
PANELS = "8f9b4aa4825fa504660d7dae602214da0f1f50b09d654ae43011169ca4e8f251"
GENERATORS = "e82c608ca089b76a44494ffddad110545f8dfbfb48c265499121882c03f5f535"
SOURCES = (
    "pair_kernel/__init__.py",
    "pair_kernel/layout.py",
    "pair_access/__init__.py",
    "pair_access/lookup.py",
    "pair_probability/__init__.py",
    "pair_probability/layout.py",
    "../hl-block200/data.py",
)


def identity():
    """Bind the prior teacher-free P2, panel inventories and this capture separately."""
    reader = reader_identity()
    raw = (HERE.parent / "pair_kernel/result.json").read_bytes()
    need(
        reader["capture"] == READER
        and sha256(raw).hexdigest() == PANELS
        and sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() == DESIGN
        and source_hash(HERE.parent, SOURCES) == GENERATORS
        and VARIANTS == VIEWS,
        "unexpected reader, transfer sources, design or panels",
    )
    public = json.loads(raw)
    inventories = {}
    for name in NAMESPACES:
        inventories[name] = {}
        for view in VIEWS:
            panel = public[name][view]
            need(panel["both_pages"] == panel["rows"] == 192, "unexpected public coverage")
            inventories[name][view] = panel["inventory"]
    return dict(
        version="frozen-transfer-v1",
        design=DESIGN,
        reader=reader,
        panels=PANELS,
        generators=GENERATORS,
        inventories=inventories,
        capture=source_hash(HERE, ("__init__.py", "protocol.py", "capture.py")),
        axes=[list(NAMESPACES), 12, list(VIEWS), 4, ["00", "01", "10", "11"]],
    )


def cases(inventories):
    """Verify the complete matched panel before returning any quartet."""
    result = []
    for name, layouts in zip(NAMESPACES, transfer(), strict=True):
        need(len(layouts) == 12, "layout coverage")
        digests = {key: sha256() for key in VIEWS}
        for layout in layouts:
            need(tuple(layout) == VIEWS, "unexpected view order")
            for view, group in layout.items():
                need(len(group) == 4, "expected four queries")
                for k, item in enumerate(group):
                    q = item.q
                    need(
                        item.row_index == tuple(i ^ k for i in range(4))
                        and sorted(q.order) == list(range(4))
                        and len(q.rows) == 4
                        and len({row[-48:-32] for row in q.rows}) == 1
                        and all(
                            len(row) == 1312
                            and row[-32:] == bytes(32)
                            and row[:-48] == group[0].q.rows[i ^ k][:-48]
                            for i, row in enumerate(q.rows)
                        ),
                        "wrong archive, query or execution order",
                    )
                    digests[view].update(bytes.fromhex(q.digest()))
                    result.append((view, item))
        observed = {key: value.hexdigest() for key, value in digests.items()}
        need(observed == inventories[name], "transfer inventory drift")
    need(len(result) == 480, "transfer coverage")
    return result


def addresses(item, selected):
    """Check the ordered pair independently of P2, never use it to steer inference."""
    need(len(selected) == 4, "missing selection")
    for row, pair in zip(item.q.rows, selected, strict=True):
        need(
            len(pair) == 2
            and pair[0] != pair[1]
            and all(type(p) is int and 0 <= p < 79 for p in pair)
            and tuple(pair) == direct(row[:-32])
            and tuple(sorted(pair)) == item.pages,
            "missing, wrong or reordered native pair",
        )


def score(view, item, selected):
    """After observing all features, infer each queried bit from its varying column."""
    need(view in VIEWS and len(selected) == 4, "incomplete scoring case")
    rows = item.q.rows
    query = (rows[0][-48:-40], rows[0][-40:-32])
    origin = 82 if view == "unseen" else 80
    values = {}
    for p in item.pages:
        pages = [r[16 * p : 16 * p + 16] for r in rows]
        key = pages[0][:8]
        changes = [col for col in zip(*pages, strict=True) if len(set(col)) > 1]
        need(
            key in query and all(page[:8] == key for page in pages) and len(changes) == 1,
            "missing key or ambiguous value",
        )
        values[p] = (key, tuple(v - origin for v in changes[0]))
    bits, labels = [], []
    for i, (row, pair) in enumerate(zip(rows, selected, strict=True)):
        need(tuple(sorted(pair)) == item.pages, "unexpected queried pages")
        keys = [values[p][0] for p in pair]
        native = tuple(values[p][1][i] for p in pair)
        label = int(native[0] == native[1])
        need(
            row[-48:-32] == b"".join(query)
            and len(set(keys)) == 2
            and set(keys) == set(query)
            and tuple(native[keys.index(k)] for k in query) == divmod(i, 2)
            and LABELS[i] == 90 + label,
            "wrong query, label or counterfactual order",
        )
        bits.append(native)
        labels.append(label)
    return bits, labels
