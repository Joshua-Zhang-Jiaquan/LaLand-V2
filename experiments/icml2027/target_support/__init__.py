"""Post-score stratification on the original lexical decisions. No link to training."""

from typing import NamedTuple

import numpy as np

from bridge_probe.control import lexical

DOCUMENTS = 236
BLOCKS = 8
DRAWS = 10000
CELLS = ("neither", "native_only", "cropped_only", "both")


class Support(NamedTuple):
    group: int
    count: int
    first: int
    four: int
    verbatim: bool


def require(ok, why):
    if not ok:
        raise ValueError(why)


def decide(prefix, local_start):
    """Two ordered calls. Neither lookup sees a subsequent token."""
    require(
        prefix.ndim == 1
        and len(prefix) % 32 == 0
        and prefix.dtype.kind in "iu"
        and 0 < local_start < len(prefix) - 64
        and local_start % 16 == 0,
        "bad visible cut",
    )
    offset = local_start // 16
    native = lexical(prefix)
    local = tuple(p + offset for p in lexical(prefix[local_start:]))
    return native, local


def support(prefix, native, local, local_start, target):
    """The target joins only after both historical pairs have been fixed."""
    n = len(prefix) // 16
    first = local_start // 16
    require(
        prefix.ndim == 1
        and prefix.size % 32 == 0
        and local_start % 16 == 0
        and 0 < first < n - 3
        and len(target) == 4
        and min(local) >= first
        and all(
            len(pair) == len(set(pair)) == 2 and min(pair) >= 0 and max(pair) < n - 1
            for pair in (native, local)
        ),
        "invalid causal support",
    )
    pages = prefix.reshape(n, 16)
    suffix = tuple(prefix[-4:].tolist())
    target = tuple(target)
    far = [p for p in native if p < first]
    require((native != local) == bool(far), "unexpected local ranking")
    ends = []
    for p in far:
        row = tuple(pages[p].tolist())
        ends.extend(row[j + 4 : j + 8] for j in range(12) if row[j : j + 4] == suffix)
    group = 1 if ends else (2 if far else 0)
    verbatim = target in ends

    def code(length):
        code = 0
        for bit, pair in enumerate((native, local)):
            hits = any(
                tuple(pages[p, j : j + length]) == target[:length]
                for p in pair
                for j in range(17 - length)
            )
            code |= int(hits) << bit
        return code

    a, b = code(1), code(4)
    require((b & a) == b and (not verbatim or b & 1), "inconsistent support")
    return Support(group, len(ends), a, b, verbatim)


def classify(tokens):
    x = np.asarray(tokens)
    require(
        x.shape == (16384,)
        and x.dtype.kind in "iu"
        and x.min() >= 0
        and x.max() < 248070,
        "unregistered prompt",
    )
    blocks = []
    for i in range(16128, 16384, 32):
        a, b = decide(x[:i], 12288)
        blocks.append(support(x[:i], a, b, 12288, x[i : i + 4]))
    return blocks


def unpack(records, field):
    arr = np.array([[r[field] for r in rows] for rows in records], dtype=np.float64)
    require(
        arr.shape == (2, DOCUMENTS, BLOCKS, 3, 2)
        and np.isfinite(arr).all()
        and arr.min() >= 0,
        "invalid source losses",
    )
    columns = {}
    for j, arm in enumerate(("F1", "F2")):
        short, native, cropped = np.moveaxis(arr[j], 2, 0)
        columns[arm + "_address"] = (cropped - native)[:, :, 0]
        columns[arm + "_address_off"] = (cropped - native)[:, :, 1]
        columns[arm + "_remaining"] = (short - cropped)[:, :, 0]
        columns[arm + "_context"] = (short - native)[:, :, 0]
        columns[arm + "_pointer_component"] = (cropped - native)[:, :, 0] - (
            cropped - native
        )[:, :, 1]
    for key in ("address", "address_off", "context"):
        columns["extra_" + key] = columns["F2_" + key] - columns["F1_" + key]
    return columns


def groups(rows):
    a = np.array(rows, dtype=np.int64)
    require(a.shape == (DOCUMENTS, BLOCKS, 5), "missing blocks")
    tag, n, one, four, repeat = np.moveaxis(a, 2, 0)
    require(
        np.isin(tag, [0, 1, 2]).all()
        and (n >= 0).all()
        and ((tag == 1) == (n > 0)).all()
        and np.isin(one, range(4)).all()
        and np.isin(four, range(4)).all()
        and ((one & four) == four).all()
        and np.isin(repeat, [0, 1]).all()
        and ((repeat == 0) | ((tag == 1) & ((four & 1) > 0))).all(),
        "inconsistent strata",
    )
    remote = tag != 0
    all_blocks = np.ones_like(n, dtype=bool)
    masks = {
        "all": all_blocks,
        "local": tag == 0,
        "cue": tag == 1,
        "other_remote": tag == 2,
        "remote_unique": n == 1,
        "remote_multiple": n >= 2,
        "cue_verbatim": repeat == 1,
        "cue_no_verbatim": (tag == 1) & (repeat == 0),
    }
    for key in ("all", "cue", "other_remote"):
        for name, codes in (("one", one), ("four", four)):
            for i, label in enumerate(CELLS):
                masks[f"{key}_{name}_{label}"] = masks[key] & (codes == i)
    require(
        np.array_equal(masks["remote_unique"] | masks["remote_multiple"], masks["cue"])
        and np.array_equal(masks["cue"] | masks["other_remote"], remote),
        "prospective strata mismatch",
    )
    return masks


def estimate(mask, cols, w):
    n = mask.sum(1)
    count = int(n.sum())
    docs = int((n > 0).sum())
    require(
        mask.dtype == bool
        and mask.shape == (DOCUMENTS, BLOCKS)
        and w.shape == (DRAWS, DOCUMENTS),
        "bad panel",
    )
    den = w @ n
    valid = den > 0
    eligible = docs >= 10 and int(valid.sum()) >= DRAWS * 0.99
    x = np.stack([(v * mask).sum(1) for v in cols.values()], axis=1)
    totals = x.sum(0)
    bands = [None] * len(cols)
    if eligible:
        m = (w @ x)[valid] / den[valid, None]
        bands = np.quantile(m, [0.025, 0.975], axis=0).T.tolist()
    return dict(
        documents=docs,
        blocks=count,
        empty_draws=int((~valid).sum()),
        effects={
            k: dict(
                conditional=float(t / count) if count else None,
                contribution=float(t / (DOCUMENTS * BLOCKS)),
                ci95=b,
            )
            for k, t, b in zip(cols, totals, bands, strict=True)
        },
    )


def verify(result):
    def verify_sum(parent, children):
        r = result[parent]
        require(r["blocks"] == sum(result[k]["blocks"] for k in children), "lost block")
        for name, t in r["effects"].items():
            total = sum(result[k]["effects"][name]["contribution"] for k in children)
            require(abs(total - t["contribution"]) < 1e-10, "incomplete effect")

    for group in ("all", "cue", "other_remote"):
        for code in ("one", "four"):
            verify_sum(group, [f"{group}_{code}_{label}" for label in CELLS])
    verify_sum("all", ["cue", "local", "other_remote"])
    verify_sum("cue", ["cue_verbatim", "cue_no_verbatim"])
    verify_sum("cue", ["remote_unique", "remote_multiple"])
    for item in result.values():
        for arm in ("F1", "F2"):
            cols = item["effects"]
            require(
                abs(
                    cols[arm + "_address"]["contribution"]
                    + cols[arm + "_remaining"]["contribution"]
                    - cols[arm + "_context"]["contribution"]
                )
                < 1e-10,
                "context arithmetic",
            )


def summarize(supports, records):
    masks = groups(supports)
    for rows in records:
        require(
            len(rows) == DOCUMENTS
            and all(
                [z.group for z in item] == v["group"]
                for item, v in zip(supports, rows, strict=True)
            ),
            "changed class",
        )
    weights = np.random.default_rng(42).multinomial(
        59, np.full(59, 1 / 59), size=(DRAWS, 4)
    )
    w = weights.astype(np.float64).reshape(DRAWS, DOCUMENTS)
    del weights
    results = {}
    for field in ("first", "mean"):
        cols = unpack(records, field)
        data = {k: estimate(mask, cols, w) for k, mask in masks.items()}
        verify(data)
        results[field] = data
    return results
