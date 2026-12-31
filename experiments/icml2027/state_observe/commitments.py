"""Typed state and two-row input witnesses. All byte reads occur outside timing."""

from dataclasses import dataclass

import numpy as np
import torch

import state_measure as m
from stream_update.state import fingerprint, state
from training.qualification import sample
from vocab_qualify.protocol import check, pin


def _model_hash(model, weights):
    # The fixed reader uses a deterministic teacher target basis that is
    # deliberately absent from checkpoints but affects every update.
    saved = set(model.state_dict())
    extra = {k: v for k, v in model.named_buffers() if k not in saved}
    return (
        m.digest(dict(state_dict=weights, nonpersistent=fingerprint(extra))) if extra else weights
    )


@torch.no_grad()
def fingerprints(model, opt, step, *, gradients):
    """Fingerprint an unwrapped student after restore or immediately after a clipped update."""
    check(
        type(step) is int and step > 0 and isinstance(opt, torch.optim.AdamW),
        "expected a populated AdamW state",
    )
    parameters = [p for p in model.parameters() if p.requires_grad]
    check(
        len(parameters) == 237
        and all(
            p in opt.state
            and isinstance(opt.state[p].get("step"), torch.Tensor)
            and opt.state[p]["step"].dtype == torch.float32
            for p in parameters
        ),
        "missing or invalid counter",
    )
    full = state(model, opt, step, gradients)
    full["model"] = _model_hash(model, full["model"])
    m._state(full, step, gradients)
    if not gradients:
        return full, None
    # Same parameter order and stride as the native weight and moment sample.
    pieces = [p.grad.detach().flatten()[:: max(1, p.numel() // 16)][:16] for p in parameters]
    grads = torch.cat(pieces).cpu()
    native = sample(model, opt)
    check(native.shape == (m.SAMPLE_VALUES,) and grads.shape == (3762,), "unexpected sample shape")
    return full, fingerprint({"qualification": native, "clipped_gradients": grads})


def teacher_hash(teacher):
    check(
        not any(t.training for t in teacher.modules())
        and all(
            not p.requires_grad and p.grad is None and p.dtype == torch.float32
            for p in teacher.parameters()
        ),
        "teacher is not frozen FP32",
    )
    return _model_hash(teacher, fingerprint(teacher.state_dict()))


@dataclass(frozen=True)
class Address:
    """Actual packet coordinates plus its externally verified release.json SHA256."""

    width: int
    step: int
    packet: int
    begin: int
    release: str

    def __post_init__(self):
        check(
            all(type(i) is int for i in (self.width, self.step, self.packet, self.begin))
            and self.width in m.START
            and pin(self.release),
            "invalid packet witness",
        )
        i = self.step - m.START[self.width] - 1
        delta = i % ((1 << 27) // (16 * self.width))
        check(
            0 <= i < 120 and self.packet == self.step - delta and self.begin == 16 * delta,
            "incorrect packet address",
        )

    @classmethod
    def reviewed(cls, bundle, releases, *, step, begin):
        """Use the verified training.config.releases map and the opened Bundle."""
        name = bundle.path.name
        check(name.startswith("part-") and name in releases, "unregistered packet")
        packet = int(name[5:])
        check(
            name == f"part-{packet:05d}"
            and bundle.info["count"] == len(bundle.rows)
            and begin + 16 <= len(bundle.rows),
            "mismatched packet",
        )
        return cls(bundle.info["width"], step, packet, begin, releases[name])

    def fields(self):
        return [self.step, m._shape(self.step)["tokens"], self.packet, self.begin]

    def members(self, rank):
        check(type(rank) is int and 0 <= rank < m.WORLD, "wrong rank")
        return [rank, rank + m.WORLD]

    def pair(self, rank, records):
        members = self.members(rank)
        check(len(records) == 2, "expected two ordered rows")
        commitment = m.digest(
            [
                "state-observe-v1",
                self.release,
                self.width,
                self.fields(),
                [
                    [j, 42 + 64 * self.step + j, row]
                    for j, row in zip(members, records, strict=True)
                ],
            ]
        )
        return [commitment, [row[1] for row in records]]


def _hash(ids, mask, t, weight, offsets):
    return fingerprint(dict(ids=ids, mask=mask, t=t, weight=weight, offsets=offsets))


def expected(bundle, address, rank):
    """Independent CPU expectation from a reviewed Bundle, before either treatment."""
    n = address.width
    records = []
    for j in address.members(rank):
        i = address.begin + j
        row = bundle.rows[i]
        ids, active = bundle.get(i)
        check(
            ids.dtype == np.int64
            and ids.shape == (n,)
            and ids.min() >= 0
            and ids.max() < 248070
            and active.shape == (n,)
            and active.dtype == np.bool_,
            "invalid packet row",
        )
        answers, task = row["answers"], row["task"]
        check(
            (task == "plain" and len(answers) == 0)
            or (task in ("span", "math", "update", "related") and len(answers) == 16),
            "wrong answer inventory",
        )
        labels = np.zeros(n, dtype=bool)
        for k, (a, b) in enumerate(answers):
            check(
                type(a) is type(b) is int
                and a == n - 2048 + k * 128 + 96
                and 1 <= b - a <= 22
                and (task == "math" or b - a == 4),
                "wrong answer layout",
            )
            labels[a:b] = True
        check(np.array_equal(active, labels), "answer mask disagrees with packet")
        count = int(labels.sum())
        if not count:
            labels.fill(True)
        key = _hash(
            torch.from_numpy(ids).view(1, n),
            torch.zeros((1, n // 32, 32), dtype=torch.bool, device="cpu"),
            torch.ones((1, n // 32), dtype=torch.int64, device="cpu"),
            torch.from_numpy(labels.astype(np.float32)).view(1, n // 32, 32),
            torch.from_numpy(np.flatnonzero(labels).astype(np.int64, copy=False)),
        )
        records.append([key, count])
    return address.pair(rank, records)


def sampler(sequence):
    """Commit 120 ordered (Address, list of eight expected rank records) entries."""
    rows, releases, seen = [], {}, set()
    width = None
    for i, (at, ranks) in enumerate(sequence, 1):
        if width is None:
            width = at.width
        check(
            at.width == width
            and at.step == m.START[width] + i
            and releases.setdefault(at.packet, at.release) == at.release
            and type(ranks) is list
            and len(ranks) == m.WORLD,
            "missing or reordered address",
        )
        labels = []
        for key, pair in ranks:
            check(
                pin(key)
                and key not in seen
                and type(pair) is list
                and len(pair) == 2
                and all(type(v) is int and (v == 0 or 16 <= v <= 352) for v in pair),
                "bad rank commitment",
            )
            seen.add(key)
            labels.extend(v for v in pair if v)
        maths = sum(13 <= (4 * (at.step - 1) + j) % 20 < 17 for j in range(4))
        check(len(labels) == 4 and sum(v != 64 for v in labels) <= maths, "bad global labels")
        rows.append([*at.fields(), [[k, list(v)] for k, v in ranks]])
    check(len(rows) == 120, "incomplete sampler")
    return m.digest(rows)
