"""Chronological controls on the existing 65K development probes."""

import numpy as np
from donor_65.members import LANGUAGES, require
from window_gain import fractions, summary

OPTIONS = ("native", "cued", "newer", "cued_newer", "older")
OUTCOMES = ("exact", "removed", "latest", "unrelated", "stale")
READERS = ("F2", "H2")


def data(items):
    require(len(items) == 40, "incomplete development replay")
    scores = []
    edits = []
    for i, row in enumerate(items):
        require(
            set(row) == {"index", "outcomes", "edits", "routing"}
            and type(row["index"]) is int
            and row["index"] == i
            and type(row["routing"]) is str
            and len(row["routing"]) == 64
            and all(x in "0123456789abcdef" for x in row["routing"]),
            "wrong response order",
        )
        s, e = np.asarray(row["outcomes"]), np.asarray(row["edits"])
        require(
            s.shape == (5, 5)
            and e.shape == (5, 4)
            and s.dtype.kind in "iu"
            and e.dtype.kind in "iu"
            and np.isin(s, (0, 1)).all()
            and np.isin(e, (0, 1)).all()
            and not e[0].any()
            and not (s[:, 2] & s[:, 4]).any(),
            "invalid outcome",
        )
        require(
            np.all((s == s[:1]) | e[:, [0, 1, 2, 3, 2]].astype(bool)),
            "changed answer with identical lookup",
        )
        scores.append(s)
        edits.append(e)
    return np.stack(scores).astype(np.int64), np.stack(edits).astype(np.int64)


def analyze(records, references):
    require(set(records) == set(references) == set(READERS), "incomplete readers")
    selections = {k: data(v) for k, v in records.items()}
    require(
        [x["routing"] for x in records["F2"]] == [x["routing"] for x in records["H2"]]
        and np.array_equal(selections["F2"][1], selections["H2"][1]),
        "different inputs or policy",
    )
    rng = np.random.default_rng(42)
    weights = [fractions(20, rng) for _ in LANGUAGES]

    def contrast(x):
        require(x.shape == (40,), "not paired")
        x = x.reshape(2, 20)
        draws = sum(w @ v for w, v in zip(weights, x, strict=True)) / 2
        return dict(
            **summary(x, draws, LANGUAGES),
            increased=int((x > 0).sum()),
            decreased=int((x < 0).sum()),
            tied=int((x == 0).sum()),
        )

    by_reader = {}
    gains = []
    for arm in READERS:
        scores, edits = selections[arm]
        base = np.asarray(references[arm])
        require(
            base.shape == (40, 5)
            and base.dtype.kind in "iu"
            and np.isin(base, (0, 1)).all(),
            "invalid original reference",
        )
        mismatches = (base != scores[:, 0]).sum(0)
        totals = {
            k: {v: int(scores[:, j, i].sum()) for i, v in enumerate(OUTCOMES)}
            for j, k in enumerate(OPTIONS)
        }
        changes = {
            k: {v: int(edits[:, j, i].sum()) for i, v in enumerate(OUTCOMES[:4])}
            for j, k in enumerate(OPTIONS)
        }
        effects = {}
        for i, j in ((1, 0), (2, 0), (3, 0), (4, 0), (3, 1), (3, 2), (2, 4)):
            delta = scores[:, i] - scores[:, j]
            effects[OPTIONS[i] + "_minus_" + OPTIONS[j]] = {
                k: contrast(delta[:, n]) for n, k in enumerate(OUTCOMES)
            }
        by_reader[arm] = dict(
            counts=totals,
            changes=changes,
            paired=effects,
            native_mismatches=dict(zip(OUTCOMES, mismatches.tolist(), strict=True)),
        )
        gains.append(scores[:, 3, 2] - scores[:, 0, 2])
    agree = not any(sum(v["native_mismatches"].values()) for v in by_reader.values())
    main = by_reader["F2"]["paired"]["cued_newer_minus_native"]
    criteria = bool(
        agree
        and main["latest"]["ci95"][0] > 0
        and main["exact"]["decreased"] == 0
        and main["unrelated"]["decreased"] == 0
        and main["removed"]["mean"] <= 0
    )
    return dict(
        rows=40,
        conditions=4,
        draws=10000,
        seed=42,
        matched_native=agree,
        primary_descriptive_criteria_met=criteria,
        readers=by_reader,
        F2_minus_H2_increment=contrast(gains[0] - gains[1]),
    )
