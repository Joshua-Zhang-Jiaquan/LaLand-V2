"""Measure the reach of frozen addresses on ordinary text without a language model."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path
import stat
import sys

import numpy as np
import torch

from data import PANEL, check, sha
from ops.controller import save
from phrase_index import worker as synthetic, reader as core, index, oracle
from shared_dev import protocol as p
from signature_dev import worker as earlier
from . import estimates, support

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DESIGN = "a7efe623412677d56e1a5ea553678f2312b164b00fde6846a47915e82d89f339"
PAIR = "d9b07037862e7c6b33dcd5b1bb736e517ecfde2d0a2459623318645ad26cd8f0"
LOOKUP = "63e1ea9dd9edd7d869d58c792439a2e400cbb1eea16cb98bb8381b55f4f66abe"
REFERENCE = "ae2da5c2e4bd702103cc7441a1a876d4544cd645842d5fe6664e55c05b7d3831"
RESULT = "bb6fbaa13d726512b250dd55aa90aa4737762c501d999b6bf480165a86ac604e"
FILES = {"__init__.py", "estimates.py", "support.py", "worker.py"}
ARMS = core.ARMS
MODES = {"single": (11, False), "stream": (7, True)}


def identity():
    check(
        __debug__
        and sha(HERE / "DESIGN.md") == DESIGN
        and {x.name for x in HERE.glob("*.py")} == FILES,
        "changed design or implementation",
    )
    for key, m in tuple(sys.modules.items()):
        if (
            key.split(".")[0] == "phrase_transfer"
            and m is not None
            and "tests" not in key.split(".")
        ):
            path = Path(m.__file__).resolve()
            check(path.parent == HERE and path.name in FILES, "mixed transfer sources")
    old, paired, prior = earlier.identity("text", PAIR)
    gate = earlier.review.pinned(earlier.HERE / "text.json", LOOKUP)
    check(
        old == gate["source"] and p.SIZES == (4096, 16384) and p.COUNTS["text"] == 128,
        "invalid signature release",
    )
    prev = earlier.review.pinned(ROOT / "results/icml2027/screens/phrase.json", RESULT)
    check(
        prev["results"]["consider_natural_followup"] is True
        and synthetic.digest(synthetic.identity()[0])
        == synthetic.digest(prev["source"])
        == REFERENCE
        and old["selector"] == prev["source"]["selector"]
        and old["gate"] == prev["source"]["gate"],
        "unapproved followup",
    )
    for k in p.ROUTES:
        source = p.identity("text", k)
        check(p.digest(source) == paired["runs"][k]["source_sha256"], "changed parent")
    source = dict(
        protocol="phrase-natural-support-v1",
        device="cpu",
        split="development",
        exploratory=True,
        eligible_for_nomination=False,
        scheduled_training=False,
        language_model=False,
        design=DESIGN,
        code=p.digest({k: sha(HERE / k) for k in FILES}),
        data=PANEL,
        parent=PAIR,
        lookup=LOOKUP,
        operator=REFERENCE,
        synthetic=RESULT,
        selector=old["selector"],
        gate=old["gate"],
        seed=20261230,
        draws=10000,
        lengths=list(p.SIZES),
        arms=list(ARMS),
        documents=256,
        blocks_per_length=2048,
    )
    return source, old, paired, prior, gate


def _private(path):
    check(
        path.resolve() == path
        and not path.is_relative_to(ROOT)
        and path.is_dir()
        and path.stat().st_uid == os.geteuid()
        and not stat.S_IMODE(path.stat().st_mode) & 0o077,
        "private directory required",
    )


def reference(a, paired):
    result = {}
    for k in p.ROUTES:
        path = getattr(a, k)
        _private(path)
        info = paired["runs"][k]
        rows, seconds = p.open_packet(path, p.identity("text", k), info["receipt"])
        check(seconds == info["wall_seconds"], "changed parent packet")
        result[k] = rows
    return result


def select(prefix, split):
    check(
        prefix.ndim == 1
        and prefix.dtype == np.dtype("<i4")
        and not prefix.flags.writeable
        and len(prefix) % 32 == 0
        and any(n - 256 <= len(prefix) < n for n in p.SIZES)
        and 0 <= prefix.min() <= prefix.max() < 248070,
        "need a clean visible prefix",
    )
    routes = index.choices(prefix, split=split)
    oracle.check(prefix, routes)
    for arm, r in routes.items():
        core.validate(prefix, r)
        check(
            len(r.postings) == (55 if arm[1] == "1" else 62)
            and r.work["verification_pairs"] == int(arm[-1]) * 81 * len(r.candidates),
            "wrong comparison cost",
        )
    return routes


def predict(prefixes, frozen, mode):
    batch, split = MODES[mode]
    routes = [select(x, split) for x in prefixes]
    items = [core.item(x, t) for x, row in zip(prefixes, routes, strict=True) for t in row.values()]
    choices = []
    for start in range(0, len(items), batch):
        choices.extend(core.support(*frozen, items[start : start + batch]))
    decisions = iter(choices)
    out = [{arm: core.Read(r, *next(decisions)) for arm, r in row.items()} for row in routes]
    check(next(decisions, None) is None, "extra decisions")
    return out


def prefixes(docs, n):
    check(docs.shape == (2, 16384) and n in p.SIZES, "original document pairing")
    return [
        np.frombuffer(doc[-n:][:cut].astype("<i4", copy=False).tobytes(), dtype="<i4")
        for doc in docs
        for cut in range(n - 256, n, 32)
    ]


def verify_previous(docs, n, parents, outputs, frozen):
    """Reproduce every historical pair and support-only statistic from the two parents."""
    observer, _ = frozen
    for route in p.ROUTES:
        pair = parents[route]["result"][str(n)]
        reader = observer if route == "protected" else observer.reader
        earlier.audit.text_batch(pair, docs, n, route, reader)
        expected = [tuple(q) for record in pair for q in record["pairs"]]
        actual = [r["P0R0"].route for r in outputs]
        check(
            expected == [x.lexical if route == "native" else x.protected for x in actual],
            "different baseline search",
        )
    check(len(observer.traces) == 1, "unexpected historical observation")
    _, top, use, flags = observer.traces.pop()
    for row, ids, both, flag in zip(outputs, top.tolist(), use.tolist(), flags, strict=True):
        main = row["P0R0"]
        check(
            (main.ids, main.use, main.accept) == (tuple(ids), both, flag.lookup),
            "changed original reader or signature",
        )
    return flags


def _reshaped(rows):
    def collect(cases):
        check(len(cases) == 2048 and all(tuple(x) == ARMS for x in cases), "incomplete comparison")
        return {
            a: {k: np.array([x[a][k] for x in cases]).reshape(4, 64, 8) for k in cases[0][a]}
            for a in ARMS
        }

    return {n: collect(cases) for n, cases in rows.items()}


def compare(a, frozen, refs, gate):
    traces = {str(n): [] for n in p.SIZES}
    rows = {k: [] for k in traces}
    work = {k: {arm: Counter() for arm in ARMS} for k in rows}
    proof = sha256()
    for i, (label, args) in enumerate(p.inputs(a.data, "text")):
        docs, d, j = args
        key = p.key(label, args)
        parents = {r: refs[r][i] for r in refs}
        check(
            i * 2 == 64 * d + j
            and label == "text"
            and all(q["key"] == key and q["label"] == label for q in parents.values()),
            "changed ordering",
        )
        for n in p.SIZES:
            k = str(n)
            clean = prefixes(docs, n)
            results = predict(clean, frozen, a.mode)
            traces[k].extend(verify_previous(docs, n, parents, results, frozen))
            truth = docs[:, -256:].reshape(16, 32)[:, :4].tolist()
            for x, gold, y in zip(clean, truth, results, strict=True):
                item = support.evaluate(x, tuple(gold), y)
                rows[k].append(item)
                for arm, v in y.items():
                    route = v.route
                    proof.update(
                        synthetic.code(
                            (
                                route.postings,
                                route.candidates,
                                route.lexical,
                                route.protected,
                                route.bridge,
                                v.use,
                                v.ids,
                                v.accept,
                                item[arm],
                            )
                        )
                    )
                    work[k][arm].update(route.work)
                    work[k][arm].update(queries=1, candidates=len(route.candidates))
        if (i + 1) % 16 == 0:
            print("paired batches", i + 1, flush=True)
    for k, flags in traces.items():
        check(earlier.decisions.coverage(flags) == gate["results"]["coverage"][k], "baseline drift")
        check(all(c["queries"] == 2048 for c in work[k].values()), "missing work")
    return dict(results=estimates.summarize(_reshaped(rows)), work=work, proof=proof.hexdigest())


def main():
    os.umask(0o077)
    p0 = ArgumentParser(allow_abbrev=False)
    p0.add_argument("mode", choices=("identity", *MODES))
    for k in ("selector", "gate-a", "gate-b", "out", "native", "protected", "data"):
        p0.add_argument("--" + k, type=Path)
    p0.add_argument("--expected")
    a = p0.parse_args()
    source, old, paired, prior, gate = identity()
    if a.mode == "identity":
        print(p.digest(source))
        return
    check(
        a.expected == p.digest(source)
        and all(
            getattr(a, k)
            for k in ("out", "native", "protected", "data", "selector", "gate_a", "gate_b")
        ),
        "missing inputs",
    )
    check(
        a.data.resolve() == a.data
        and a.data.is_dir()
        and a.out.resolve() == a.out
        and not a.out.exists()
        and not any(a.out.is_relative_to(q) for q in (a.native, a.protected, a.data)),
        "invalid input or output",
    )
    _private(a.out.parent)
    refs = reference(a, paired)
    with torch.inference_mode():
        frozen = core.frozen(a, old, prior)
        report = compare(a, frozen, refs, gate)
        check(identity()[0] == source and refs == reference(a, paired), "input changed")
        core.frozen(a, old, prior)
    value = dict(source=source, **report)
    save(a.out, value, exclusive=True)
    print("complete", sha(a.out), flush=True)


if __name__ == "__main__":
    main()
