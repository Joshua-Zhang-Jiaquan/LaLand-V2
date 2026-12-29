"""Review the frozen training-only ordering. Write aggregates to a new private file."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

from .support import (
    BETA,
    LENGTHS,
    VOCAB,
    WIDTH,
    Panel,
    check_prefix,
    conflicts,
    partition,
    require,
    slot,
    targets,
)

ROOT = Path(__file__).resolve().parent
SCREENS = ROOT.parents[2] / "results/icml2027/screens"
ORDERING = "2f6dd6b8087736c851d4647ec3a540a06b181c38c6be58301a55dacabb0b9f92"


def commitments(ordering):
    """Authenticate public receipts transitively from one fixed ordering commitment."""
    fit = ordering.fit
    load = ordering.review.pinned
    ranked = load(SCREENS / "copy-calibration-ordering.json", ORDERING)
    training = load(SCREENS / "copy-calibration-training.json", ranked["training"])
    reference = load(SCREENS / "copy-calibration-reference.json", ranked["reference"])
    base = ROOT.parent / "copy_calibration"
    for module in (ordering, fit, ordering.recheck, ordering.review):
        require(
            Path(module.__file__).resolve() == base / (module.__name__.split(".")[-1] + ".py"),
            "different calibration source",
        )
    digest = fit.digest
    review = digest([ordering.sha(base / f) for f in ("recheck.py", "review.py")])
    version = digest([ordering.sha(base / f) for f in ("ordering.py", "ORDERING.md")] + [review])
    require(
        ranked["version"] == version
        and reference["review"] == review
        and ranked["post_hoc"] is ranked["positive_third"] is True
        and reference["training"] == ranked["training"]
        and reference["matched_counts"] is reference["matched_threshold"] is True
        and training["split"] == reference["split"] == ranked["split"] == "training"
        and training["provenance"] == fit.identity()
        and (ordering.mix.BETA, ordering.mix.ACTIVE, fit.LENGTHS) == (BETA, WIDTH, LENGTHS),
        "unrecognized frozen protocol",
    )
    code = ("__init__.py", "support.py", "diagnostic.py", "README.md")
    pin = digest([ORDERING, {f: ordering.sha(ROOT / f) for f in code}])
    return training, reference, ranked, pin


def packet(fit, role):
    """The two ordinary roles and two linked roles are disjoint requests."""
    table = {
        "calibration": (fit.CAL, "part-02561"),
        "natural": (fit.OUT, "part-04609"),
        "fit": (fit.FIT, "screen"),
        "separate": (fit.OUT, "part-04609"),
    }
    require(role in table, "unknown training role")
    item, name = table[role]
    require(item[0] == name, "misassigned training role")
    return item


def plain_rows(root, item, source, np):
    """Second sequential view of the pinned rows, with no second resident memory map."""
    name, _, digest = item
    spec = source._manifest(root, name, digest)
    path = root / name
    rows = json.loads(source._verified(path / "rows.json", spec["rows"]))
    require(
        len(rows) == 4096 and Counter(r["task"] for r in rows) == spec["tasks"],
        "wrong row inventory",
    )
    indices = [i for i, r in enumerate(rows) if r["task"] == "plain"]
    require(len(indices) == 3072 and not any(rows[i]["answers"] for i in indices), "plain rows")
    del rows
    width = 16384 * 4
    with source._file(path / "tokens.u32").open("rb") as stream:
        require(
            os.fstat(stream.fileno()).st_size == 4096 * width
            and hashlib.file_digest(stream, "sha256").hexdigest() == spec["tokens"],
            "wrong token inventory",
        )
        for ordinal, row in enumerate(indices):
            stream.seek(row * width)
            document = np.frombuffer(stream.read(width), dtype="<u4")
            require(len(document) == 16384 and int(document.max()) < VOCAB, "invalid plain row")
            yield ordinal, document


class Capture:
    """Reuse the original FP32 decision and its associated normalized copy distribution."""

    def __init__(self, reader):
        self.reader = reader
        self.mass = None

    def address(self, items):
        require(self.mass is None, "repeated address call")
        self.mass, top, use = self.reader.address(items)
        for (_, pages, _), enabled, ids in zip(
            items, use.tolist(), self.mass.ids.tolist(), strict=True
        ):
            expected = list(pages[0]) + (list(pages[1]) if enabled else [-1] * 16)
            require(ids == expected, "wrong source pages for the frozen selector")
        return self.mass, top, use


def evaluate(mass, top, row, gold):
    ids = mass.ids[row].tolist()
    return tuple(
        slot(p, y, ids, weights)
        for p, y, weights in zip(top[row].tolist(), gold, mass.value[row].tolist(), strict=True)
    )


def ordinary(ordering, root, reader, state, training, role, calibration=None):
    fit = ordering.fit
    require(
        role in ("calibration", "natural") and (role == "calibration") == (calibration is not None),
        "wrong calibration role",
    )
    item = packet(fit, role)
    documents = plain_rows(root, item, fit.source, ordering.np)
    cutoff = state["threshold"]
    panel = Panel(cutoff, role)
    values = []
    for batch, items in enumerate(fit.plain(root, item, LENGTHS)):
        capture = Capture(reader)
        features, scores, top = ordering.inputs(items, capture, state["weights"])
        require(
            len(items) == len(scores) == len(features) == 256
            and top.shape == (256, WIDTH)
            and capture.mass.value.shape == (256, WIDTH, 32)
            and capture.mass.ids.shape == (256, 32),
            "invalid address inventory",
        )
        values.extend(scores)
        if calibration is not None:
            calibration.record(features, scores)
        for j in range(16):
            ordinal, document = next(documents)
            require(ordinal == batch * 16 + j, "different training row order")
            start = j * 16
            for index, item_feed in enumerate(items[start : start + 16]):
                check_prefix(document, index, item_feed)

            def observe(index):
                return evaluate(capture.mass, top, start + index, targets(document, index))

            panel.record(ordinal, scores[start : start + 16], observe)
    require(
        next(documents, None) is None
        and panel.seen == 3072
        and ordering.recheck.summarize(values, cutoff) == training[role],
        "different ordinary counts",
    )
    result = panel.actual()
    expected = training[role]
    all_on = result["all_activated"]
    require(
        all_on["documents"] == expected["active_documents"]
        and all_on["blocks"] == sum(r["active_blocks"] for r in expected["by_length"].values())
        and all(
            (result["activated_by_length"][k]["documents"], all_on["blocks_by_length"][k])
            == (r["active_documents"], r["active_blocks"])
            for k, r in expected["by_length"].items()
        ),
        "incomplete activated inventory",
    )
    return panel, result


def linked_match(ids, gold):
    """Linked proposals use all scored labels, with the original right padding."""
    n = sum(y >= 0 for y in gold)
    require(
        len(ids) == len(gold) == WIDTH
        and n > 0
        and all(0 <= y < VOCAB for y in gold[:n])
        and all(y == -2 for y in gold[n:]),
        "invalid linked labels",
    )
    return ids[:n] == gold[:n]


def linked_items(rows):
    return [r[0]["protected"] for r in rows]


def linked_peak(ordering, root, reader, state, role, calibration, receipts):
    training, reference, ranked, _ = receipts
    fit = ordering.fit
    require(role in ("fit", "separate"), "wrong linked role")
    total = complete = 0
    positives, values = [], []
    for rows in fit.prior.packets(root, packet(fit, role)):
        items = linked_items(rows)
        x, scores, top = ordering.inputs(items, reader, state["weights"])
        for feature, score, ids, row in zip(x, scores, top.tolist(), rows, strict=True):
            total += 1
            if score is None:
                continue
            complete += 1
            if linked_match(ids, row[1].tolist()):
                positives.append(feature)
                values.append(score)
    if role == "fit":
        expected = training["fit"]["linked_complete"], training["fit"]["positive"]
    else:
        expected = (
            sum(t["complete"] for t in training["linked"].values()),
            reference["linked"]["eligible_correct"],
        )
    require(
        total == 16384
        and (complete, len(values)) == expected
        and calibration.compare(positives, values) == ranked[role],
        "linked ordering not reproduced",
    )
    return max(values)


def inspect(ordering, root, reader, state, receipts):
    training, _, ranked, _ = receipts
    calibration = ordering.Calibration()
    cal, cal_active = ordinary(ordering, root, reader, state, training, "calibration", calibration)
    require(
        calibration.seen == cal.seen * 16
        and calibration.best == cal.best
        and calibration.third() == state["threshold"] > 0
        and cal.seen == ranked["documents"]
        and len(cal.maxima) == ranked["eligible_documents"],
        "wrong calibrated maxima",
    )
    sets = []
    for role in ("fit", "separate"):
        peak = linked_peak(ordering, root, reader, state, role, calibration, receipts)
        sets.append(conflicts(cal.best, peak, ranked[role]))
    conflict, remaining = partition(set(cal.best), *sets)
    require({b.document for b in cal.active} <= conflict, "active calibration outside conflict")
    _, out_active = ordinary(ordering, root, reader, state, training, "natural")
    return dict(
        calibration_maxima=dict(
            documents=cal.seen,
            ineligible_documents=cal.seen - len(cal.best),
            eligible_documents=len(cal.best),
            identical_conflict_sets=True,
            conflict=cal.selected(conflict),
            remaining=cal.selected(remaining),
        ),
        actual_activations=dict(calibration=cal_active, separate=out_active),
    )


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("data", "selector", "first", "repeat", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and args.out.resolve() == args.out
        and not args.out.is_relative_to(args.data.resolve())
        and not args.out.is_relative_to(ROOT.parents[2])
        and not args.out.exists()
        and not args.out.is_symlink()
        and args.out.parent.is_dir(),
        "need CPU and new private output outside data and repository",
    )
    from copy_calibration import ordering

    root = ordering.fit.source._root(args.data)
    receipts = commitments(ordering)
    training, _, ranked, version = receipts
    state = ordering.review.models(args.first, args.repeat, training["gate"])
    require(all(state[k] == training[k] for k in ("fit", "calibration")), "wrong frozen fits")
    with ordering.torch.inference_mode():
        result = inspect(ordering, root, ordering.mix.Frozen(args.selector), state, receipts)
    require(commitments(ordering) == receipts, "source or receipt drift")
    report = dict(
        split="training",
        post_hoc=True,
        eligible_for_nomination=False,
        version=version,
        ordering=ORDERING,
        training=ranked["training"],
        reference=ranked["reference"],
        gate=training["gate"],
        beta=BETA,
        **result,
    )
    print("copy support", ordering.fit.exclusive(args.out, report))


if __name__ == "__main__":
    main()
