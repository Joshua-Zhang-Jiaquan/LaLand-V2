"""Document-paired summaries from a private, frozen pivot replay."""

from itertools import product

import numpy as np

from . import panel

MODELS = ("H1", "F2")
PROMPTS = ("intact", "moved")
LAYOUTS = ("base", "world0", "world1")
BANDS = ("early", "late")
DRAWS = 10000
DOCS = tuple(product(panel.LANGUAGES, panel.DOCS))
SHAPE = (len(DOCS), 16)


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _ids(seq, n, high):
    _check(
        type(seq) is list and len(seq) == n and all(type(i) is int and 0 <= i < high for i in seq),
        "invalid page or token IDs",
    )
    return tuple(seq)


def _entry(result, j):
    _check(
        type(result) is dict
        and set(result) == {"later", "earlier", "complete", "pages", "prediction"},
        "wrong score fields",
    )
    _check(
        all(
            type(result[k]) is int and result[k] in (0, 1) for k in ("later", "earlier", "complete")
        )
        and result["earlier"] + result["later"] <= 1,
        "invalid score",
    )
    pages = _ids(result["pages"], 2, (panel.TAIL + 128 * j + 96) // panel.PAGE - 1)
    _check(pages[0] != pages[1], "duplicate retrieval")
    prediction = _ids(result["prediction"], 4, panel.VOCAB)
    return pages, prediction


def _validate_key(rows, j, expected):
    band, pivot_original, newer_world = expected
    routes, known, emitted, pivot_slots, pivot_locations = {}, {}, {}, set(), set()
    for row in rows:
        _check(
            type(row) is dict
            and set(row)
            == {"band", "pivot_original_latest", "pivot_newer_world", "first", *PROMPTS}
            and row["first"] is (j == 0)
            and row["band"] == band
            and row["pivot_original_latest"] is pivot_original
            and type(row["pivot_newer_world"]) is int
            and row["pivot_newer_world"] == newer_world,
            "inconsistent pivot assignment",
        )
        for p in PROMPTS:
            _check(type(row[p]) is list and len(row[p]) == 3, "wrong layout count")
            for k, result in enumerate(row[p]):
                pages, prediction = _entry(result, j)
                route = (pages, result["complete"])
                _check(routes.setdefault((p, k), route) == route, "models used different retrieval")
                pivot_newer = pivot_original if k == 0 else k - 1 == newer_world
                if result["complete"]:
                    slot = pages.index(max(pages) if pivot_newer else min(pages))
                    pivot_slots.add(slot)
                    if k:
                        pivot_locations.add(pages[slot])
                    for page in pages:
                        early = page == min(pages) if k == 0 else band == "early"
                        lo, hi = (2, 31) if early else (40, 77)
                        _check(
                            page % 8 == 0 and lo * 8 <= page <= hi * 8,
                            "complete outside source band",
                        )
                # Derive the original version identity from physical age. Neither
                # a repeated prediction nor a known version may change identity.
                current_is_orig = pivot_original == pivot_newer
                role = (
                    current_is_orig
                    if result["later"]
                    else not current_is_orig if result["earlier"] else None
                )
                _check(
                    emitted.setdefault(prediction, role) == role,
                    "one prediction has different roles",
                )
                if role is not None:
                    _check(known.setdefault(role, prediction) == prediction, "inconsistent version")
    _check(
        len(pivot_slots) <= 1 and len(pivot_locations) <= 1, "pivot identity or position changed"
    )
    for k in range(3):
        left, right = (routes[p, k] for p in PROMPTS)
        if left[1] and right[1]:
            _check(left[0] == right[0], "complete pair changed under prompt control")
        if set(left[0]) == set(right[0]):
            _check(left[1] == right[1], "inconsistent support")


def _validate(records):
    _check(type(records) is dict and set(records) == set(MODELS), "wrong models")
    _check(
        all(type(x) is list and len(x) == len(DOCS) for x in records.values()), "wrong inventory"
    )
    for d, (domain, index) in enumerate(DOCS):
        docs = [records[m][d] for m in MODELS]
        for doc in docs:
            _check(
                type(doc) is dict
                and set(doc) == {"meta", "rows"}
                and type(doc["rows"]) is list
                and len(doc["rows"]) == 16
                and type(doc["meta"]) is dict
                and doc["meta"].get("domain") == domain
                and doc["meta"].get("id") == index
                and doc["meta"].get("task") == "update",
                "unexpected document",
            )
        meta = docs[0]["meta"]
        _check(meta == docs[1]["meta"], "unpaired sources")
        # Coordinates alone determine group membership, independently of
        # observed positions, text and answers. Dummy slots supply no evidence.
        for b, members, _, latest in panel._design(meta, [(j, j + 16) for j in range(16)]):
            for side, j in enumerate(members):
                _validate_key([doc["rows"][j] for doc in docs], j, (BANDS[b], latest, side))


def _weights():
    rng = np.random.default_rng(panel.SEED)
    draws = rng.integers(4, size=(DRAWS, 2, 4))
    draws[:, 1] += 4
    weights = np.zeros((DRAWS, len(DOCS)))
    np.add.at(weights, (np.arange(DRAWS)[:, None], draws.reshape(DRAWS, -1)), 1)
    return weights


def _fraction(values, mask):
    n = int(mask.sum())
    count = int(values[mask].sum())
    return dict(n=n, count=count, rate=count / n if n else None)


def _effect(a, b, mask, weights):
    # Recompute the denominator in each whole-document resample. In particular,
    # a document with zero dual hits must not acquire a zero success rate.
    diff = a.astype(float) - b
    x = diff[mask]
    sums = (diff * mask).sum(axis=1)
    totals = mask.sum(axis=1)
    numer = np.einsum("ij,j->i", weights, sums)
    denom = np.einsum("ij,j->i", weights, totals)
    keep = denom > 0
    interval = (
        np.quantile(numer[keep] / denom[keep], [0.025, 0.975]).tolist() if keep.any() else None
    )
    out = dict(
        n=int(x.size),
        wins=int((x > 0).sum()),
        losses=int((x < 0).sum()),
        delta=float(x.mean()) if x.size else None,
        ci95=interval,
    )
    if not keep.all():
        out["defined_draws"] = int(keep.sum())
    return out


def _table(docs, prompt):
    rows = [r for d in docs for r in d["rows"]]

    def col(field):
        return np.asarray([r[field] for r in rows]).reshape(SHAPE)

    def field(key):
        values = np.asarray([[v[key] for v in r[prompt]] for r in rows])
        return np.moveaxis(values.reshape((*SHAPE, 3, -1)), 2, 0)

    later, earlier, full = [field(k)[..., 0].astype(bool) for k in ("later", "earlier", "complete")]
    pred = field("prediction")
    newer = col("pivot_newer_world")
    return dict(
        later=later,
        earlier=earlier,
        full=full,
        pages=field("pages"),
        unchanged=(pred[1] == pred[2]).all(axis=-1),
        both=later[1] & later[2],
        complete=full[1] & full[2],
        pivot_newer=np.where(newer == 0, later[1], later[2]),
        pivot_older=np.where(newer == 0, earlier[2], earlier[1]),
        mean=(later[1].astype(float) + later[2]) / 2,
    )


def _contrast(tables, mask, weights):
    out = _effect(tables["H1"]["both"], tables["F2"]["both"], mask, weights)
    out["complete"] = int((tables["H1"]["complete"] & mask).sum())
    for m, t in tables.items():
        out[m] = _fraction(t["both"], mask)
        out[m]["ci95"] = _effect(t["both"], np.zeros(SHAPE), mask, weights)["ci95"]
        out[m]["pivot_when_newer"] = _fraction(t["pivot_newer"], mask)["rate"]
        out[m]["pivot_when_older"] = _fraction(t["pivot_older"], mask)["rate"]
    return out


def _endpoint(tables, weights):
    out = _contrast(tables, np.ones(SHAPE, dtype=bool), weights)
    out["given_complete"] = _contrast(tables, tables["H1"]["complete"], weights)
    return out


def _paired_rates(new, old, mask, weights):
    out = _effect(new, old, mask, weights)
    out["treatment_rate"] = float(new[mask].mean()) if out["n"] else None
    out["reference_rate"] = float(old[mask].mean()) if out["n"] else None
    return out


def _model(t, weights):
    all_keys = np.ones(SHAPE, dtype=bool)
    later, earlier = t["later"], t["earlier"]
    out = {}
    for k, name in enumerate(LAYOUTS):
        a, b = int(later[k].sum()), int(earlier[k].sum())
        out[name] = dict(
            later=a,
            earlier=b,
            neither=all_keys.size - a - b,
            complete=int(t["full"][k].sum()),
            later_given_complete=_fraction(later[k], t["full"][k]),
        )
    out.update(
        both_later=int(t["both"].sum()),
        both_earlier=int((earlier[1] & earlier[2]).sum()),
        unchanged=int(t["unchanged"].sum()),
        given_complete=_fraction(t["both"], t["complete"]),
        pivot_choice=dict(
            when_newer=_fraction(t["pivot_newer"], all_keys),
            when_older=_fraction(t["pivot_older"], all_keys),
            newer_minus_older=_effect(t["pivot_newer"], t["pivot_older"], all_keys, weights),
        ),
        mean_minus_original=_paired_rates(t["mean"], later[0], all_keys, weights),
    )
    out["mean_minus_original"]["given_complete"] = _paired_rates(
        t["mean"], later[0], t["complete"] & t["full"][0], weights
    )
    return out


def _prompt(intact, moved, weights):
    left, right = intact["H1"], moved["H1"]
    out = {"routing": {}}
    for k, name in enumerate(LAYOUTS):
        a, b = left["pages"][k], right["pages"][k]
        changed = (a != b).any(-1)
        different = (np.sort(a, axis=-1) != np.sort(b, axis=-1)).any(-1)
        out["routing"][name] = dict(
            changed=int(changed.sum()),
            set_changed=int(different.sum()),
            reordered_only=int((changed & ~different).sum()),
            gained=int((right["full"][k] & ~left["full"][k]).sum()),
            lost=int((left["full"][k] & ~right["full"][k]).sum()),
        )
    common = left["complete"] & right["complete"]
    all_keys = np.ones(SHAPE, dtype=bool)
    for m in MODELS:
        a, b = intact[m], moved[m]
        out[m] = dict(
            moved_minus_intact=_effect(b["both"], a["both"], all_keys, weights),
            given_complete=_paired_rates(b["both"], a["both"], common, weights),
            baseline_moved_minus_intact=_effect(b["later"][0], a["later"][0], all_keys, weights),
        )
    return out


def summarize(records):
    """Validate paired reports and return aggregate outcomes without IDs or predictions.

    Every contrast uses its named first term minus the second, treatment
    minus reference for prompt and original comparisons, and H1 minus F2
    for the primary, moved and slice summaries. Wins
    count strictly positive within-key changes. A zero denominator yields
    None, and intervals omit undefined resamples with their count disclosed.
    The caller is responsible for binding the private records to source receipts.
    """
    _validate(records)
    weights = _weights()
    data = {p: {m: _table(records[m], p) for m in MODELS} for p in PROMPTS}
    rows = [r for doc in records["H1"] for r in doc["rows"]]
    early = np.array([r["band"] == "early" for r in rows]).reshape(SHAPE)
    pivot = np.array([r["pivot_original_latest"] for r in rows]).reshape(SHAPE)
    first = np.array([r["first"] for r in rows]).reshape(SHAPE)
    english = np.arange(len(DOCS))[:, None] < len(panel.DOCS)
    masks = dict(
        early=early,
        late=~early,
        pivot_original_latest=pivot,
        pivot_original_stale=~pivot,
        english=np.broadcast_to(english, SHAPE),
        chinese=np.broadcast_to(~english, SHAPE),
        first=first,
    )
    return dict(
        version=panel.VERSION,
        documents=len(DOCS),
        keys=int(first.size),
        bootstrap=dict(
            draws=DRAWS, seed=panel.SEED, unit="document", stratified_by="language", pointwise=True
        ),
        primary=_endpoint(data["intact"], weights),
        moved=_endpoint(data["moved"], weights),
        models={m: {p: _model(data[p][m], weights) for p in PROMPTS} for m in MODELS},
        prompt=_prompt(data["intact"], data["moved"], weights),
        slices={
            k: {p: _contrast(data[p], mask, weights) for p in PROMPTS} for k, mask in masks.items()
        },
    )
