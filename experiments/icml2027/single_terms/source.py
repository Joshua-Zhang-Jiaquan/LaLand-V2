"""Join the two archived mean witnesses to the original, immutable token rows."""

from dataclasses import dataclass
from hashlib import sha256
from math import fsum

from endpoint_correction import WIDTHS, discrepancy, fingerprint, need
from endpoint_correction.stats import DOMAINS
from first_read import first_row
from ordinary_terms import ENDPOINT, SHARED

from . import HERE, ONE, PRIOR, anchors

KEYS = tuple((domain, j) for domain in DOMAINS for j in range(64))


@dataclass(frozen=True, repr=False)
class Panel:
    header: dict
    docs: object
    native: object
    common: tuple
    tags: tuple
    means: tuple


def _means(one, frames, sources, prior, paired):
    """Both archives have already passed their independent full-directory receipts."""
    need(len(one) == len(frames) == len(sources) == 256, "missing reference rows")
    a = [first_row(f, prior["header"], s, i) for i, (f, s) in enumerate(zip(one, sources))]
    live = [{w: dict(live=r[w]["one"]) for w in WIDTHS} for r in a]
    need(discrepancy(live, sources) == prior["drift"], "different one-read training records")
    for w in WIDTHS:
        for field, values, ref in (
            ("one", a, prior["estimates"]["heads"]["native"][w]["levels"]["one"]),
            ("neither", [x["scores"] for x in frames], paired["summary"]["losses"][w]["neither"]),
        ):
            means = [r[w][field] for r in values]
            need(
                ref["mean"] == fsum(means) / 256
                and ref["by_domain"] == {
                    d: fsum(means[j * 64:(j + 1) * 64]) / 64 for j, d in enumerate(DOMAINS)
                },
                "different archived loss",
            )
    return {
        "F1": tuple(r["short"]["one"] for r in a),
        "F2": tuple(r["scores"]["short"]["neither"] for r in frames),
    }


def _joined(docs, keys, common, raw, sources):
    need(
        keys == KEYS and len(raw) == len(sources) == len(docs) == 256
        and len(common) == len(set(common)) == 16 and set(common) <= set(keys)
        and all(sum(d == k[0] for k in common) == 4 for d in DOMAINS),
        "unmatched sources or shared controls",
    )
    result = []
    for key, doc, other, s in zip(keys, docs, raw, sources, strict=True):
        need(
            type(s["id"]) is int and key == (s["domain"], s["id"])
            and s["tokens"] == 256 and s["span"] == 16384
            and other.tobytes() == doc.tobytes()
            and s["source"] == sha256(doc).hexdigest()
            and s["suffix"] == sha256(doc[-256:]).hexdigest(),
            "different document, order or suffix",
        )
        result.append([key, s["source"], sha256(doc[-4096:]).hexdigest(), s["suffix"]])
    return result


def prepare(root, pilot, endpoint, one, ordinary, shared, primary, base, arm, ordinary_receipt):
    first, second, f2 = anchors(arm, ordinary_receipt)
    from ordinary_terms.capture import replay

    # Rebuild the full F2 binding, including both native CE streams on all 272 rows.
    docs, keys, scores, common = replay(
        root, pilot, endpoint, ordinary, ordinary_receipt,
        shared=shared, primary=primary, base=base, include_shared=True,
    )
    import numpy as np
    from endpoint_correction.capture import prefix
    from first_read import capture

    native = scores["native"]
    need(
        docs.shape == (256, 16384) and docs.dtype == np.dtype("<u4")
        and native.shape == (256, 256) and native.dtype == np.float64
        and not docs.flags.writeable and not native.flags.writeable,
        "mutable or incomplete original",
    )
    h, f1, raw, sources = capture.prepare(root, pilot, "F1", first["header"]["boundary"])
    need(h == first["header"], "different one-read implementation")
    joined = _joined(docs, keys, common, raw, sources)
    del raw

    # The F2 replay verified every tag. Reopen that exact receipt to take its
    # first-only means without loading another checkpoint or scoring a token.
    rows, _ = prefix(endpoint, second["header"], second["receipt"], True)
    original, _ = prefix(one, h, first["receipt"], True)
    means = _means(original, rows, sources, first, second)[arm]
    identity = f1 if arm == "F1" else f2
    need(
        identity["arm"] == arm and identity["step"] == 11778 and identity["positions"] == 10**10
        and identity["checkpoint"] == (first if arm == "F1" else second)["header"]["checkpoint"],
        "unbound reader",
    )
    header = dict(
        version="single-terms-v1", reader=identity, mode="native" if arm == "F1" else "as_single",
        split="development", pointer=True, precision=h["precision"], torch=h["torch"],
        first=ONE, first_receipt=first["receipt"], correction=ENDPOINT,
        correction_receipt=second["receipt"], ordinary=PRIOR, ordinary_receipt=ordinary_receipt,
        shared=SHARED, exclusions=fingerprint(common), sources=fingerprint(joined),
        documents=256, span=16384, window=4096, targets=256,
        implementation={
            n: sha256((HERE / n).read_bytes()).hexdigest()
            for n in ("__init__.py", "source.py", "capture.py")
        },
    )
    tags = tuple(fingerprint([header, i, j, a["tag"], b["tag"]])
                 for i, (j, a, b) in enumerate(zip(joined, original, rows, strict=True)))
    return Panel(header, docs, native, common, tags, means)
