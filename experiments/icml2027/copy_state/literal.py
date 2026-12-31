"""Independent scalar recurrence with a literal dense probability mixture."""

from dataclasses import dataclass
import hashlib
import math

import torch

from . import check
from .controls import ALL


@dataclass(frozen=True)
class History:
    running: float = 0.0
    last: float = 0.0
    gates: float = 0.0

    def shifts(self, fits, slot, g):
        check(0 <= slot < 32 and 0 <= g <= 1, "invalid pre-token state")
        common = (1.0, g + g - 1.0, float(slot == 0))

        def value(key, x):
            return math.fsum(
                w * v for w, v in zip(fits[key]["weights"], x, strict=True)
            )

        return {
            "A": 0.0,
            "B": value("B", (1.0,)),
            "C": value("C", common),
            "D": value("D", (*common, self.running)),
            "D_zero": value("D", (*common, 0.0)),
            "Last": value("Last", (*common, self.last)),
            "Gate": value("Gate", (*common, self.gates)),
            "Slot": value("Slot", (*common, slot / 31.0)),
        }

    def observed(self, g, q):
        check(0.0 <= g <= 1.0 and 0.0 <= q <= 1.0, "probability outside unit interval")
        last = (q - g) * 0.125
        return History(
            0.875 * self.running + last, last, 0.875 * self.gates + 0.125 * g
        )


def probabilities(logits, addresses, pointer):
    check(
        logits.ndim == pointer.ndim == 2
        and addresses.shape == pointer.shape
        and logits.size(0) == pointer.size(0)
        and addresses.dtype == torch.long
        and 0 <= int(addresses.min())
        and int(addresses.max()) < logits.size(1),
        "invalid dense support",
    )
    word = logits.double().softmax(dim=1)
    by_id = torch.zeros_like(word)
    by_id.scatter_add_(1, addresses, pointer.double().softmax(dim=1))
    check(
        torch.isfinite(word).all() and torch.isfinite(by_id).all(),
        "invalid probabilities",
    )
    return word, by_id


def literal_block(logits, pointer, addresses, pair, targets, fits, *, evidence=0):
    """Normalize every vocabulary entry. Read targets only after computing shifts.

    The digest covers both dense component distributions and all mixing weights.
    They determine every predicted probability, including unsupported tokens.
    """
    check(
        logits.ndim == 2
        and len(logits) == len(pointer) == len(pair) == len(targets) == 32
        and pair.shape == (32, 2)
        and 0 <= evidence <= 32
        and targets.dtype == torch.long
        and targets.shape == (32,)
        and int(targets.min()) >= 0
        and int(targets.max()) < logits.size(-1)
        and torch.isfinite(pair).all(),
        "wrong decoder block",
    )
    state = History()
    values = {k: [] for k in ALL}
    evidence_rows = []
    max_error = 0.0
    for start in range(0, 32, 8):
        sl = slice(start, start + 8)
        v, p = probabilities(logits[sl], addresses[sl], pointer[sl])
        for j in range(8):
            i = start + j
            gate = pair[i].double()
            g = float(gate.softmax(0)[1])
            shifts = state.shifts(fits, i, g)
            mix = gate.repeat(len(ALL), 1)
            mix[:, 1] += mix.new_tensor([shifts[key] for key in ALL])
            mix = mix.softmax(1)
            if i < evidence:
                h = hashlib.sha256()
                for a in (v[j], p[j], mix):
                    h.update(a.contiguous().numpy().tobytes())
                evidence_rows.append((h.hexdigest(), tuple(shifts[k] for k in ALL)))
            label = int(targets[i])
            original = None
            for key, (keep, copy) in zip(ALL, mix, strict=True):
                distribution = keep * v[j] + copy * p[j]
                residual = abs(float(distribution.sum()) - 1.0)
                check(residual < 1e-10, "mixture mass error")
                max_error = max(max_error, residual)
                prob = float(distribution[label])
                check(
                    math.isfinite(prob) and 0 < prob <= 1.0 + 1e-12,
                    "invalid token score",
                )
                values[key].append(-math.log(prob))
                if key == "A":
                    original = prob
            q = g * float(p[j, label]) / original
            check(-1e-12 <= q <= 1.0 + 1e-12, "invalid posterior")
            state = state.observed(g, max(0.0, min(1.0, q)))
    return values, evidence_rows, max_error
