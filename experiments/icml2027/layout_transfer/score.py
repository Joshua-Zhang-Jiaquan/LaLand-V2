"""Prefix-only callbacks and answer-blind shape validation for synthetic layouts."""

from dataclasses import dataclass
import re

import numpy as np

from . import panel
from .panel import PAGE, WIDTH, VOCAB, require


@dataclass(frozen=True)
class Readout:
    pages: np.ndarray
    address: np.ndarray
    used: np.ndarray | None = None
    initial: np.ndarray | None = None
    generated: np.ndarray | None = None


def _array(value, shape, low, high):
    x = np.asarray(value)
    require(
        x.shape == shape and x.dtype.kind == "i" and np.all((x >= low) & (x < high)),
        "wrong shape, type or ID range",
    )
    return x.astype(np.int64, copy=True)


def _validate(readout, prefix):
    require(type(readout) is Readout, "a Readout is required")
    b = len(prefix)
    pages = _array(readout.pages, (b, 2), -1, WIDTH // PAGE - 1)
    require(np.all((pages[:, 0] != pages[:, 1]) | (pages[:, 0] == -1)), "duplicate selected page")
    used = pages >= 0 if readout.used is None else np.asarray(readout.used).copy()
    require(
        used.shape == pages.shape and used.dtype.kind == "b" and not np.any(used & (pages < 0)),
        "invalid active support mask",
    )
    addresses = _array(readout.address, (b, 4), -1, VOCAB)
    sources = prefix.reshape(b, -1, PAGE)[np.arange(b)[:, None], pages.clip(min=0)]
    allowed = np.where(used[:, :, None], sources, -1).reshape(b, 2 * PAGE)
    supported = (addresses[:, :, None] == allowed[:, None, :]).any(-1)
    require(np.all(supported | (addresses == -1)), "address outside the visible, retained pages")
    require(
        (readout.generated is None) == (readout.initial is None),
        "incomplete generation diagnostics",
    )
    if readout.generated is None:
        return Readout(pages, addresses, used)
    return Readout(
        pages,
        addresses,
        used,
        _array(readout.initial, (b,), 0, VOCAB),
        _array(readout.generated, (b, 4), 0, VOCAB),
    )


def _measure(label, r, i):
    pages = r.pages[i]
    used = set(pages[r.used[i]])
    guessed = tuple(r.address[i])
    width = sum(x >= 0 for x in guessed)
    values = dict(
        abstain=width == 0, partial=0 < width < 4, full=width == 4, used_two=len(used) == 2
    )
    if label.required:
        reply = label.required[-1]
        complete = set(label.required).issubset(pages)
        supported = set(label.required).issubset(used)
        exact = guessed == label.answer
        values.update(
            reply_first=pages[0] == reply,
            reply_second=pages[1] == reply,
            route_complete=complete,
            support_complete=supported,
            address_exact=exact,
            missed_route=not complete,
            discarded_support=complete and not supported,
            wrong_address=supported and not exact,
            correct_with_support=supported and exact,
            correct_without_support=not supported and exact,
        )
        if label.old:
            values.update(stale_address=guessed == label.old)
    else:
        values.update(foil_address=guessed == label.removed_foil)
    if r.generated is not None:
        initial = r.initial[i]
        generated = tuple(r.generated[i])
        values.update(first_changed=initial != generated[0])
        if label.required:
            values.update(
                initial_top1=initial == label.answer[0],
                generated_first=generated[0] == label.answer[0],
                generated_exact=generated == label.answer,
                generated_with_correct_address=generated == label.answer and exact,
                generated_without_correct_address=generated == label.answer and not exact,
            )
            if label.old:
                values.update(stale_generation=generated == label.old)
        else:
            values.update(
                foil_generation=generated == label.removed_foil,
                hidden_generation=generated == label.answer,
            )
    return {k: int(v) for k, v in values.items()}


def evaluate(reader, *, baseline, batch=15):
    """Run only the pinned single-query family design with a trusted local callable."""
    from .summary import aggregate

    require(type(batch) is int and 1 <= batch <= 32, "bounded batch size required")
    records = {}
    schema = None
    for family, cases in enumerate(panel.families()):
        for begin in range(0, len(cases), batch):
            data = cases[begin : begin + batch]
            # A bytes-backed array cannot be made writable. Only clean prefix IDs are passed.
            raw = np.stack([x for x, _ in data]).astype("<i4", copy=False).tobytes()
            prefix = np.frombuffer(raw, dtype="<i4").reshape(-1, WIDTH)
            result = reader(prefix)
            require(
                type(result) is dict
                and baseline in result
                and 1 <= len(result) <= 12
                and all(type(k) is str and re.fullmatch("[a-z][a-z0-9_]{0,31}", k) for k in result),
                "invalid method panel",
            )
            observed = {name: _validate(z, prefix) for name, z in result.items()}
            current = {k: r.generated is not None for k, r in observed.items()}
            if schema is None:
                schema = current
            require(schema == current, "method panel changed across batches")
            for name, r in observed.items():
                rows = records.setdefault(name, {})
                for i, (_, label) in enumerate(data):
                    key = label.condition, family, label.offset, label.shift
                    require(key not in rows, "duplicate observation")
                    rows[key] = _measure(label, r, i)
    return aggregate(records, baseline)
