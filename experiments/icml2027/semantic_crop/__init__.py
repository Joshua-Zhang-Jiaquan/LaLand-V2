"""Attach a frozen contextual reader to a cut-down semantic key store."""

import numpy as np

from local_addresses import mapping


def check(ok, message):
    if not ok:
        raise ValueError(message)


def memory(width):
    """Element counts of two explicit query-key matrix products per document."""
    check(type(width) is int and width in (4096, 16384), "unsupported semantic width")
    return dict(width=width, ids=16384*4, earlier_ids=12288*4, bf16=width*640*2,
                earlier_bf16=(width-4096)*640*2, expanded=width*640*4,
                address_cells=258*width, opportunity_cells=256*width,
                similarity_macs=(256+258)*width*640)


def _keys(bits, width):
    check(isinstance(bits, np.ndarray) and bits.dtype == np.uint16
          and bits.shape == (width, 640), "expected a BF16 key tape")
    z = (bits.astype(np.uint32) << 16).view(np.float32)
    check(np.isfinite(z).all(), "nonfinite states")
    return z


def assemble(recent, archive=None, *, rotate=False):
    """The archive argument must end immediately before the short neural prompt begins."""
    short = _keys(recent, 4096)
    check(type(rotate) is bool, "invalid rotation")
    if archive is None:
        check(not rotate, "rotation requires an archive")
        return short
    early = _keys(archive, 12288)
    if rotate:
        early = np.roll(early, 6144, axis=0)
    return np.concatenate((early, short))


def group_mass(matrix, ids):
    """Independent reduction in the global dictionary. End slots are new and remainder."""
    n = len(ids)
    check(matrix.ndim == 2 and matrix.shape[0] == n and ids.shape == (n, 62)
          and (ids >= -1).all() and (ids < matrix.shape[1]).all(), "incorrect grouping")
    out = np.zeros((n, 64), dtype=np.float64)
    i, j = np.nonzero(ids >= 0)
    out[i, j+1] = matrix[i, ids[i, j]]
    out[:, -1] = matrix.sum(1) - out.sum(1)
    check((out[:, -1] > -2.e-11).all(), "negative residual")
    return out


def _same(a, b):
    check(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all() and
          np.allclose(a, b, atol=1.e-10, rtol=1.e-8), "local and global group mass disagree")


def inputs(parent, hidden):
    ids = parent["r"]["words"]
    n, v = parent["parent"].shape
    check(n == 256 and v == len(ids) and len(hidden) in (4096, 16384)
          and hidden.shape == (len(hidden), 640) and hidden.dtype == np.float32
          and np.isfinite(hidden).all(), "incorrect reader inputs")
    o = parent["ordinal"]
    check(len(o) == len(parent["x"]) and len(o) in (4096, 16384)
          and len(o) >= len(hidden), "incorrect history layout")
    check(np.array_equal(ids[o[:-1]], parent["x"][:-1]), "wrong word alignment")
    return mapping(o, v, local=len(hidden), n=n)


def build(t, parent, hidden, profiles, matrices):
    """Use the registered model's feature and probability functions supplied by the caller.

    t implements the original transfer_observation interface. Only dot and
    confidence-weighted semantic retrieval use local numbering.
    """
    n, v = parent["parent"].shape
    o = parent["ordinal"]
    crop = inputs(parent, hidden)
    semantic = t.address(hidden, parent["r"]["words"][crop.words], crop.ordinal, n, matrices)
    dots = semantic["dot"][2:]
    p, stats = t.cc.mass(dots, crop.ordinal, crop.width, "all", 8.)
    cache = crop.lift(p)
    columns, group, dist = t.rf.pt.components(parent, cache, .2)
    slots = crop.select(columns)
    lag, observed = t.rf.pt.history(dots, crop.ordinal, crop.width, 8., slots)
    _same(observed, group["cache"])
    _same(observed, group_mass(cache, columns))
    missing = slots < 0
    check((observed[:, 1:-1][missing] == 0).all() and (lag[:, 1:-1][missing] == 0).all(),
          "semantic history for a missing word")
    _, peak = t.best(parent["parent"], parent["r"], parent["escape"])
    env = np.column_stack((np.exp(parent["r"]["high"]), peak,
                           np.minimum(cache, parent["parent"]).sum(1), parent["r"]["entropy"]))
    x, z = t.rf.pt.describe(group, lag, stats, env)
    row = dict(x=x, z=z, p=group["p"])
    dense = {"dot": cache}
    for tag in profiles:
        logits = t.addr.logits(semantic, t.addr.profile(tag))
        history, q = t.rf.pt.history(logits, crop.ordinal, crop.width, 1., slots)
        row[tag] = t.rf.extra(q, history, group)
        check((q[:, 1:-1][missing] == 0).all() and (history[:, 1:-1][missing] == 0).all(),
              "semantic evidence for a missing word")
        if tag == "ratio":
            raw = t.cc.mass(logits, crop.ordinal, crop.width, "all", 1.)[0]
            dense["ratio"] = crop.lift(raw)
            _same(q, group_mass(dense["ratio"], columns))
    check("ratio" in dense, "missing registered profile")
    row.update(cost=dist.assess(parent)["cost"], label=t.rf.pt.assign(parent, columns),
               parent=-np.log(parent["gold"]))
    for name, p in dense.items():
        row["simple_"+name] = t.rf.label(p, o)
    return row, columns, dist, dense


def evidence(t, parent, hidden, ids, mode, bundle, matrices):
    """Use long IDs for lexical diversity, local positions with global IDs for opportunities."""
    crop = inputs(parent, hidden)
    crop.select(ids)
    words = parent["r"]["words"]
    context, fields = t.diversity.extract(parent["ordinal"], ids)
    projection, short, inside, raw = matrices
    latent = hidden @ projection
    normal = t.op.shortlist(latent, short)
    vectors = t.cc.keys(hidden, "dot")
    start = len(hidden)-len(ids)
    selected = t.pack.prescriptions(bundle, mode)
    styles = [k for k in t.op.STYLES
              if k == "nearest" or any(a == "opportunity" and
                                       bundle[a]["models"][b]["style"] == k
                                       for a, b in selected.values())]
    check("nearest" in styles, "missing nearest opportunities")
    result = {}
    names = None
    for j in range(0, len(ids), 32):
        rows = np.arange(j, min(j+32, len(ids)))
        sim = vectors[start+rows] @ vectors.T
        for style in styles:
            a, fields_now = t.op.calculate(latent, normal, inside, raw, words, crop.local_full,
                                           sim, ids[rows], start+j, np.arange(len(rows)), style)
            if names is None:
                names = fields_now
            check(tuple(names) == tuple(fields_now) and a.shape == (len(rows), 64, len(names))
                  and a.dtype == np.int8, "opportunity fields changed")
            if style not in result:
                result[style] = np.empty((len(ids), 64, len(names)), np.int8)
            result[style][rows] = a
    return dict(context=context, names=np.array(fields)), dict(names=np.array(names), **result)
