"""Training-side adapters for a future release. No imports replace existing workers."""

from dataclasses import dataclass
from types import SimpleNamespace

from data import PANEL, TOKENIZER, check
from training import objective


@dataclass(frozen=True)
class Shape:
    shape: tuple


class OrderedBundle:
    """Keep slot metadata, labels and physical payloads together without copying text."""

    def __init__(self, schedule, start, original):
        part = schedule.bundle(start)
        expected = (part.count * part.batch, part.width)
        check(
            original.path.name == part.name
            and tuple(original.x.shape) == expected
            and len(original.rows) == len(part.indices)
            and original.info["tokenizer"] == TOKENIZER
            and original.info["dev"] == (PANEL if start == 1 else None),
            "only the verified training release with this shape",
        )
        self.original = original
        self.schedule = schedule
        self.part = part
        self.rows = [original.rows[i] for i in part.indices]
        self.x = Shape(expected)  # forbid direct unscheduled token indexing
        for i in range(0, len(self.rows), part.batch):
            objective.Batch.from_rows(self.rows[i : i + part.batch], part.width)

    def get(self, index):
        check(type(index) is int and 0 <= index < len(self.rows), "ordered row")
        return self.original.get(self.part.indices[index])


def inputs(bundle, begin, indices, step, device, recipe):
    """Use the native mask/AR corruption and return independent latent subsequences."""
    check(isinstance(bundle, OrderedBundle), "missing training order")
    part, schedule = bundle.part, bundle.schedule
    check(
        schedule.accepts(recipe)
        and type(step) is int
        and part.start <= step < part.start + part.count
        and begin == (step - part.start) * part.batch
        and len(indices) > 0
        and len(set(indices)) == len(indices)
        and all(type(j) is int and 0 <= j < part.batch for j in indices),
        "wrong training cursor",
    )
    # Only this small argument to objective.inputs receives the corruption base.
    # The training Recipe, run ID, checkpoint seed and serving inputs remain untouched.
    options = SimpleNamespace(
        model=recipe.model, architecture=recipe.architecture, seed=schedule.root("corruption")
    )
    rows, linked, mask_keys = objective.inputs(bundle, begin, indices, step, device, options)
    check(
        mask_keys == [schedule.row_key("corruption", step, j) for j in indices],
        "changed corruption code",
    )
    return rows, linked, [schedule.row_key("latent", step, j) for j in indices]
