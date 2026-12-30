"""Independent document bootstrap and aggregate evidence audit for the 16K reads."""

import math

import numpy as np


_LANGUAGES = ("english", "chinese")
_TASKS = ("span", "related", "math", "update")
_CONDITIONS = ("original", "removed", "latest", "unrelated", "source_shift", "query_earlier")
_ARMS = ("FF", "RF", "FR", "RR")
_RECENT = 4064


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _fields(obj, keys):
    _require(type(obj) is dict and obj.keys() == set(keys), "unexpected record fields")


def _integer(value, minimum, maximum):
    _require(type(value) is int and minimum <= value <= maximum, "invalid integer metric")


def _item(item, condition):
    _fields(item, ("tokens", "distances", "arms"))
    _integer(item["tokens"], 3, 4)
    distances = item["distances"]
    required = 2 if condition in ("related", "math") else int(condition != "removed")
    _require(type(distances) is list and len(distances) == required, "required evidence count")
    for distance in distances:
        _integer(distance, 4097 if condition in _TASKS else 1, 16384 - 32)
    _require(len({(d - 1) // 16 for d in distances}) == required, "repeated evidence page")
    far = sum(distance > _RECENT for distance in distances)

    arms = item["arms"]
    _fields(arms, _ARMS)
    stale = condition in ("update", "latest")
    keys = {"first", "exact", "causal_nll", "selected", "far_slots"}
    if stale:
        keys.add("stale")
    for name in _ARMS:
        row = arms[name]
        _fields(row, keys)
        # The initial masked prediction and the final reveal can differ.
        _integer(row["first"], 0, 1)
        _integer(row["exact"], 0, 1)
        if stale:
            _integer(row["stale"], 0, 1 - row["exact"])
        loss = row["causal_nll"]
        _require(
            type(loss) is float and loss >= 0 and math.isfinite(loss * item["tokens"]),
            "invalid causal NLL",
        )
        slots = row["far_slots"]
        _integer(slots, 0, 2 if name[1] == "F" else 0)
        # A required page can only occupy a slot on its own side of the cutoff.
        _integer(row["selected"], 0, min(far, slots) + min(required - far, 2 - slots))
    for search in ("F", "R"):
        for key in ("selected", "far_slots"):
            _require(arms["F" + search][key] == arms["R" + search][key], "state changed search")


def _validate(records):
    _require(type(records) is list and len(records) == 72, "wrong document count")
    for index, doc in enumerate(records):
        _fields(doc, ("kind", "language", "task", "id", "answers"))
        if index < 32:
            kind, language, task, number = "linked", index // 16, _TASKS[index % 4], 20 + index % 16
            conditions = (task,) * 16
        else:
            language, number = divmod(index - 32, 20)
            kind, task, conditions = "single", "single", _CONDITIONS
        _integer(doc["id"], number, number)
        _require(
            (doc["kind"], doc["language"], doc["task"]) == (kind, _LANGUAGES[language], task),
            "wrong document order",
        )
        answers = doc["answers"]
        _require(type(answers) is list and len(answers) == len(conditions), "wrong query count")
        for item, condition in zip(answers, conditions, strict=True):
            _item(item, condition)


def _interval(grouped):
    # Each row contains four signed document totals in the original order.
    docs = np.asarray(
        [grouped[language, task] for language in _LANGUAGES for task in _TASKS], dtype=np.int16
    )
    rng = np.random.Generator(np.random.PCG64(20261230))
    draws = rng.integers(0, 4, size=(10000, 8, 4))
    totals = docs[np.arange(8)[None, :, None], draws].sum(axis=(1, 2), dtype=np.int64)
    totals.sort()

    # Linear percentiles at 1/40 and 39/40, retaining integer numerators.
    endpoints = []
    for numerator in (1, 39):
        left, weight = divmod(numerator * (len(totals) - 1), 40)
        total = (40 - weight) * int(totals[left]) + weight * int(totals[left + 1])
        endpoints.append(total / (40 * 512))
    return endpoints


def _sign(lower, upper):
    return "positive" if lower > 0 else "negative" if upper < 0 else "unresolved"


def verify(records, primary):
    """Check the paired RF minus FF linked exact outcome and the pointwise interval."""
    _validate(records)
    _fields(primary, ("gains", "losses", "ties", "n", "estimate", "ci95", "sign"))
    grouped = {(lang, task): [] for lang in _LANGUAGES for task in _TASKS}
    gains = losses = ties = 0
    for doc in records[:32]:
        total = 0
        for item in doc["answers"]:
            arms = item["arms"]
            change = arms["RF"]["exact"] - arms["FF"]["exact"]
            total += change
            gains += change == 1
            losses += change == -1
            ties += change == 0
        grouped[doc["language"], doc["task"]].append(total)

    for key, count in (("gains", gains), ("losses", losses), ("ties", ties), ("n", 512)):
        _integer(primary[key], count, count)
    point = primary["estimate"]
    _require(type(point) is float and point == (gains - losses) / 512, "wrong paired estimate")
    interval = primary["ci95"]
    _require(
        type(interval) is list
        and len(interval) == 2
        and all(type(x) is float and math.isfinite(x) for x in interval)
        and -1 <= interval[0] <= interval[1] <= 1,
        "invalid interval",
    )
    expected = _interval(grouped)
    _require(
        all(abs(a - b) <= 1e-12 for a, b in zip(expected, interval, strict=True)),
        "wrong document bootstrap",
    )
    _require(
        type(primary["sign"]) is str and primary["sign"] == _sign(*expected) == _sign(*interval),
        "wrong endpoint decision",
    )
    return True


def _counts(items):
    distances = [d for item in items for d in item["distances"]]
    lengths = [item["tokens"] for item in items]
    tokens = sum(lengths)
    stale_n = sum("stale" in item["arms"]["FF"] for item in items)
    arms = {}
    for name in _ARMS:
        rows = [item["arms"][name] for item in items]
        mass = math.fsum(
            length * row["causal_nll"] for length, row in zip(lengths, rows, strict=True)
        )
        arms[name] = dict(
            selected=sum(row["selected"] for row in rows),
            complete=sum(
                0 < row["selected"] == len(item["distances"])
                for item, row in zip(items, rows, strict=True)
            ),
            far_slots=sum(row["far_slots"] for row in rows),
            first=sum(row["first"] for row in rows),
            exact=sum(row["exact"] for row in rows),
            stale=sum(row.get("stale", 0) for row in rows) if stale_n else None,
            causal_nll=mass / tokens if tokens else None,
        )
    return dict(
        queries=len(items),
        answer_tokens=tokens,
        required_pages=len(distances),
        far_required_pages=sum(d > _RECENT for d in distances),
        min_distance=min(distances, default=None),
        max_distance=max(distances, default=None),
        stale_queries=stale_n,
        arms=arms,
    )


def _view(items, *, linked=False):
    view = {"all": _counts(items)}
    for present, suffix in ((True, "far"), (False, "recent")):
        view["ff_" + suffix] = _counts(
            [item for item in items if (item["arms"]["FF"]["far_slots"] > 0) == present]
        )
    if linked:
        for complete, suffix in ((True, "complete"), (False, "incomplete")):
            view["ff_" + suffix] = _counts(
                [
                    item
                    for item in items
                    if (item["arms"]["FF"]["selected"] == len(item["distances"])) == complete
                ]
            )
    return view


def census(records):
    """Aggregate on FF coverage and on the presence of at least one FF far slot.

    A far slot guarantees a pair change under restricted search. The complementary
    subset only certifies absence of far slots. Removed probes have no required
    evidence and contribute zero complete selections. Their depth class follows
    the original probe. Empty means and undefined distance bounds are null.
    """
    _validate(records)

    def linked(language=None, task=None):
        return _view(
            [
                item
                for doc in records[:32]
                if language in (None, doc["language"]) and task in (None, doc["task"])
                for item in doc["answers"]
            ],
            linked=True,
        )

    singles = [doc["answers"] for doc in records[32:]]
    return dict(
        linked=dict(
            overall=linked(),
            languages={lang: linked(language=lang) for lang in _LANGUAGES},
            tasks={task: linked(task=task) for task in _TASKS},
        ),
        single={
            key: _view([answers[i] for answers in singles]) for i, key in enumerate(_CONDITIONS)
        },
        original_depth={
            key: {
                condition: _counts(
                    [a[i] for a in singles if (a[0]["distances"][0] > _RECENT) == far]
                )
                for i, condition in enumerate(("original", "removed"))
            }
            for key, far in (("far", True), ("recent", False))
        },
    )
