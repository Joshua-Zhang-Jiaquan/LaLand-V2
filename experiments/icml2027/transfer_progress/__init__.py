"""Opt-in resumable wrapper around frozen_transfer.capture. No model import at startup."""

from pathlib import Path
import sys

from .journal import END, RAW, POOLED, STEP, Journal, encode, exclusive, metadata, need

__all__ = ["capture"]


def _save(result, errors, torch):
    x, y, pages = result

    def pack(t, shape):
        need(t.dtype == torch.float32 and t.device.type == "cpu" and not t.requires_grad
             and tuple(t.shape) == shape, "wrong observation")
        return t.numpy().tobytes(order="C")

    return encode(pack(x, (4, 2, 16, 16)), pack(y, (4, 2, 16)), pages, errors)


def _restore(row, errors, torch):
    pages, maxima = metadata(row)
    errors.update(maxima)

    def unpack(data, shape):
        t = torch.frombuffer(bytearray(data), dtype=torch.float32).reshape(shape)
        need(t.numpy().tobytes(order="C") == data, "changed restored features")
        return t

    return (unpack(row[:RAW], (4, 2, 16, 16)),
            unpack(row[RAW:RAW+POOLED], (4, 2, 16)), pages)


def _adapter(base, bind, progress, resume):
    """Keep the original witness reader, fit, restore, observer, scoring and file writer."""
    def prepare(inventories):
        nonlocal panel, ledger, rows, signature
        proof = base.identity()
        need(proof["inventories"] == inventories, "changed transfer inventory")
        panel = base.cases(inventories)
        signature = proof["reader"]["after"]
        ledger = Journal(progress, proof, panel)
        rows = ledger.load(resume)
        for (_, item), row in zip(panel[:len(rows)], rows, strict=True):
            base.addresses(item, metadata(row)[0])
        return panel

    def measure(net, restored, current, emit):
        need(current is panel and net is not restored, "wrong authenticated panel or model")
        start = len(rows)
        cursor, pin, sealed = 0, resume, False

        def frozen():
            need(all(base.signature(m) == signature for m in (net, restored)),
                 "reader changed across a receipt")

        def observe(first, second, item, errors):
            nonlocal cursor, pin
            need(first is net and second is restored and cursor < END
                 and panel[cursor][1] is item, "changed observation order")
            cursor += 1
            if cursor <= start:
                return _restore(rows[cursor - 1], errors, base.torch)
            result = base._observe(net, restored, item, errors)
            rows.append(_save(result, errors, base.torch))
            if cursor % STEP == 0:
                frozen()
                pin = ledger.append(rows[-STEP:])
                emit(f"transfer-receipt {cursor} {pin}")
            return result

        def score(view, item, pages):
            nonlocal sealed
            if not sealed:
                need(cursor == len(rows) == END and ledger.load(pin) == rows,
                     "missing or changed observations before scoring")
                frozen()
                sealed = True
            return base.score(view, item, pages)

        frozen()
        result = bind(base._panel, _observe=observe, score=score)(net, restored, panel, emit)
        need(sealed, "missing scoring boundary")
        return result

    panel = ledger = rows = signature = None
    return bind(base.capture, cases=prepare, _panel=measure)


def capture(source, expected, out, emit, *, progress, resume=None):
    """Run on one CPU thread. Require an external SHA-256 for a nonempty prefix."""
    from confirmation_training.binding import bind
    from frozen_transfer import capture as base

    source, out, progress = map(Path, (source, out, progress))
    need(
        sys.byteorder == "little" and base.torch.get_num_threads() == 1
        and expected == base.SOURCE and callable(emit)
        and source.resolve(strict=True) == source and source.is_file()
        and not source.is_relative_to(progress) and not out.is_relative_to(progress)
        and not progress.is_relative_to(out),
        "require the original source, one CPU thread and separate private directories",
    )
    base._fresh(out)
    need(resume is None or progress.is_dir(), "missing progress directory")
    with exclusive(progress):
        run = _adapter(base, bind, progress, resume)
        return run(source, expected, out, emit)
