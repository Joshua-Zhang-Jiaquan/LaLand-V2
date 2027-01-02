"""Investigate FP32 request-shape differences without promoting a failed clock."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from rate_archive import codec
from short_report_262 import require

from . import eligible, measure, stats

INCIDENT = "2bf37507e3ef3e5a870e408f3b6049368c934f8ec6598bd6239a023ce9f1d057"
ERRORS = ("single_vs_batch", "single_vs_reference", "batch_vs_reference",
          "scaling", "single_vs_scaled_reference", "batch_vs_scaled_reference",
          "duplicated_vs_batch", "duplicated_vs_reference")
LIMIT = 2.e-6


def original():
    path = Path(__file__).with_name("incident.json")
    raw = path.read_bytes()
    require(not path.is_symlink() and sha256(raw).hexdigest() == INCIDENT, "incident changed")
    return json.loads(raw)


def discrepancy(a):
    require(np.isfinite(a).all() and a.size > 0, "invalid comparison")
    return dict(maximum=float(np.max(np.abs(a))), outside=int((np.abs(a) > LIMIT).sum()))


def diagnose(earlier, scaled, q, single, batch):
    """Compare only the one nominated query. x2 is never used to time dense scores."""
    def fp64(a):
        return a.astype(np.float64)
    n = earlier.shape[0]
    require(earlier.shape == scaled.shape == (n, 640) and q.shape == (1, 640)
            and single.shape == batch.shape == (1, n)
            and all(z.dtype == np.float32 for z in (earlier, scaled, q, single, batch)),
            "invalid geometry")
    reference = (fp64(q) @ fp64(earlier).T) / 640
    scaled_reference = fp64(q / np.float32(np.sqrt(640))) @ fp64(scaled).T
    duplicated = measure.direct(scaled, np.repeat(q, 2, axis=0))[:1]
    values = (single - batch, single - reference, batch - reference,
              scaled_reference - reference, single - scaled_reference,
              batch - scaled_reference, duplicated - batch, duplicated - reference)
    return dict(largest_reference=float(np.max(np.abs(reference))),
                errors={k: discrepancy(v) for k, v in zip(ERRORS, values, strict=True)})


def confirm(records):
    """Require the exact failed discrepancy and every other diagnostic on this host."""
    target = original()
    require(type(records) is dict and tuple(records) == measure.HISTORIES
            and all(type(i) is int for i in records), "wrong diagnostic roster")
    require(all(set(x) == {"errors", "largest_reference"} and set(x["errors"]) == set(ERRORS)
                for x in records.values()), "incomplete diagnostic")
    result = {}
    for k in ERRORS:
        rows = [x["errors"][k] for x in records.values()]
        require(all(set(x) == {"outside", "maximum"}
                    and type(x["maximum"]) is float and np.isfinite(x["maximum"])
                    and x["maximum"] >= 0 and type(x["outside"]) is int
                    and 0 <= x["outside"] <= 12288
                    and (x["maximum"] > LIMIT) == (x["outside"] > 0)
                    for x in rows), "invalid maximum or count")
        result[k] = dict(maximum=max(r["maximum"] for r in rows),
                         histories=sum(r["outside"] > 0 for r in rows),
                         outside=sum(r["outside"] for r in rows))
    limits = [x["largest_reference"] for x in records.values()]
    require(all(type(x) is float and np.isfinite(x) and x >= 0 for x in limits)
            and max(limits) == target["largest_reference"] and target["errors"] == result
            and target["threshold"] == LIMIT and not target["original_passed"]
            and result["single_vs_batch"]["outside"] == 1, "failed incident not reproduced")
    return INCIDENT


def observe(engine, book, codes, earlier, queries, anchor, index):
    """Keep the original calls and order. Each geometry has an exact reference."""
    def matrix(x, n):
        return (type(x) is np.ndarray and x.dtype == np.float32 and x.shape == (n, 640)
                and np.isfinite(x).all())

    require(matrix(earlier, 12288) and matrix(queries, 258) and book.name == "M"
            and type(codes) is np.ndarray and codes.shape == (12288, 160)
            and codes.dtype == np.uint8, "wrong archive or query")
    scaled = earlier / np.float32(np.sqrt(640))
    exact = measure.direct(scaled, queries)
    measure._compare(exact, anchor)
    elapsed = {}
    for kind, q in zip(measure.SHAPES, (queries[2:3], queries), strict=True):
        q_ref = measure.direct(scaled, q)
        if kind == "single":
            single = q_ref.copy()
        else:
            measure._compare(q_ref, anchor)
        frozen = codec.scores(book, codes, q)
        calls = {"Q": lambda: measure.direct(scaled, q),
                 "Python": lambda: codec.scores(book, codes, q),
                 "Compiled": lambda: engine.scores(book, codes, q)}
        expected = dict(Q=q_ref, Python=frozen, Compiled=frozen)
        elapsed[kind] = measure.measure(calls, expected, index, kind)
        del frozen, expected, q_ref
    measure._compare(measure.direct(scaled, queries[2:3]), single)
    evidence = diagnose(earlier, scaled, queries[2:3], single, exact[2:3])
    return elapsed, evidence


def summarize(times, evidence):
    """A descriptive ratio can never enable the next study."""
    eligible()
    incident = confirm(evidence)
    raw = stats.summarize(times)
    raw.pop("decisions")
    return dict(raw, incident=incident, advance=False, diagnostic=True,
                compared=8*len(measure.ORDERS)*len(measure.PATHS)*sum(measure.REPEATS.values()))


def render(z):
    require(z["advance"] is False and z["diagnostic"] is True
            and z["compared"] == 1296 and z["incident"] == INCIDENT, "ineligible claim")
    table = stats.render(dict(z, decisions=stats.decisions(z["clocks"])))
    text = table.split("The CPU rule needs", 1)[0].strip()
    text = text.replace("# Earlier-key score times", "# CPU diagnostic after a failed shape check")
    return (text + " This entire clock is descriptive. The [original comparison](INCIDENT.md) "
            "failed. No larger clock follows from this table. Both measured shapes keep their "
            "original implementations. The clock excludes writes, model inference, search, "
            "reranking and decoding.\n")
