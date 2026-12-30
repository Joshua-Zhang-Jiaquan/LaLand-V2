"""Aggregate the frozen read-horizon panel. No document-level scores leave this module."""

import numpy as np

DOMAINS = ("english", "chinese", "math", "qa")
CELLS = ("FF", "RF", "FR", "RR")
PRIMARY = "FF_minus_RF"
PAGE_EFFECTS = ("FF_minus_FR", "RF_minus_RR", "lexical", "interaction")
SEED = 20261230
DRAWS = 10000


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _check(x, shape, dtype):
    _require(
        isinstance(x, np.ndarray)
        and not np.ma.isMaskedArray(x)
        and x.shape == shape
        and x.dtype == dtype,
        "wrong array shape or dtype",
    )
    if dtype == np.float64:
        _require(np.isfinite(x).all() and (x >= 0).all(), "invalid NLL sum")


def _documents(loss, short, affected):
    """Form all signed differences before reduction, retaining complete document clusters."""
    ff, rf, fr, rr = (loss[name] for name in CELLS)
    linear_full, linear_recent = ff - rf, fr - rr
    page_full, page_recent = ff - fr, rf - rr
    effects = {
        PRIMARY: linear_full,
        "FF_minus_FR": page_full,
        "FF_minus_RR": ff - rr,
        "FR_minus_RR": linear_recent,
        "RF_minus_RR": page_recent,
        "interaction": page_full - page_recent,
        "linear": (linear_full + linear_recent) / 2,
        "lexical": (page_full + page_recent) / 2,
    }
    docs = {name: loss[name].sum(-1) for name in CELLS}
    docs["S"] = short
    docs.update({name: x.sum(-1) for name, x in effects.items()})
    docs["RR_minus_S"] = docs["RR"] - short
    docs["FF_minus_S"] = docs["FF"] - short
    contrasts = (*effects, "RR_minus_S", "FF_minus_S")
    for label, mask in (("affected", affected), ("unaffected", ~affected)):
        docs[label] = 32 * mask.sum(-1)
        for name in PAGE_EFFECTS:
            docs[label, name] = np.where(mask, effects[name], 0.0).sum(-1)
    return docs, contrasts


def _resample(docs, loss, short):
    """Multiplicity sums and independent direct indexing, using the same draw-major indices."""
    # Each draw selects 64 documents within each domain. Never flatten across domains.
    rng = np.random.Generator(np.random.PCG64(SEED))
    ids = rng.integers(64, size=(DRAWS, 4, 64)).astype(np.uint8)
    data = np.stack(list(docs.values()), axis=-1)
    sums = np.empty((DRAWS + 1, 4, data.shape[-1]))
    sums[0] = data.sum(1)
    # Reconstruct each cell independently from the original block sums, then take
    # differences of means. No reuse of contrast columns or multiplicity weights.
    native = np.stack([*(loss[name].mean(2) / 32 for name in CELLS), short / 256], axis=-1)
    direct = np.empty((DRAWS + 1, 4, 5))
    direct[0] = native.mean(1)
    for start in range(0, DRAWS, 128):
        take = ids[start : start + 128]
        stop = start + len(take) + 1
        offset = 64 * np.arange(len(take) * 4).reshape(-1, 4, 1)
        counts = np.bincount((offset + take).ravel(), minlength=take.size).reshape(take.shape)
        sums[start + 1 : stop] = np.einsum("rdi,dik->rdk", counts, data, optimize=False)
        direct[start + 1 : stop] = native[np.arange(4)[None, :, None], take].mean(2)
    _require(np.isfinite(sums).all() and np.isfinite(direct).all(), "nonfinite bootstrap")
    return {key: sums[..., i] for i, key in enumerate(docs)}, direct


def _estimate(sums, tokens, paired=None):
    valid = tokens[1:] > 0
    n = int(valid.sum())
    result = dict(estimate=None, ci95=None, valid_draws=n)
    if tokens[0]:
        values = sums[1:][valid] / tokens[1:][valid]
        result["estimate"] = float(sums[0] / tokens[0])
        if n:
            result["ci95"] = np.quantile(values, [0.025, 0.975], method="linear").tolist()
    if paired is not None:
        result.update(
            wins=int((paired > 0).sum()),
            losses=int((paired < 0).sum()),
            ties=int((paired == 0).sum()),
        )
    return result


def _match(actual, expected):
    _require(np.allclose(actual, expected, atol=1e-11, rtol=1e-12), "bootstrap cross-check failed")


def _verify(samples, tokens, direct, primary):
    """Recompute primary endpoints by interpolating order statistics and verify every draw."""
    ff, rf, fr, rr, short = direct.T
    delta = ff - rf
    _match(samples[PRIMARY] / tokens, delta)
    _match(primary["estimate"], delta[0])
    ordered = np.sort(delta[1:])
    h = np.array([0.025, 0.975]) * (DRAWS - 1)
    i = h.astype(int)
    _match(primary["ci95"], ordered[i] + (h - i) * (ordered[i + 1] - ordered[i]))
    _match(samples["linear"] / tokens, ((ff - rr) + (fr - rf)) / 2)
    _match(samples["lexical"] / tokens, ((ff - rr) + (rf - fr)) / 2)
    _match(samples["RR_minus_S"] / tokens, rr - short)
    _match(samples["FF_minus_S"] / tokens, ff - short)
    _match((samples["linear"] + samples["lexical"] + samples["RR_minus_S"]) / tokens, ff - short)


def _group(docs, samples, direct, contrasts, far, changed):
    count = docs["S"].size
    tokens = np.full(DRAWS + 1, count * 256)
    cells = {name: _estimate(samples[name], tokens) for name in (*CELLS, "S")}
    metrics = {name: _estimate(samples[name], tokens, docs[name]) for name in contrasts}
    _verify(samples, tokens, direct, metrics[PRIMARY])
    conditional = {}
    for label in ("affected", "unaffected"):
        den = samples[label]
        keep = docs[label] > 0
        conditional[label] = dict(
            documents=int(keep.sum()),
            blocks=int(den[0] // 32),
            tokens=int(den[0]),
            contrasts={
                name: _estimate(samples[label, name], den, docs[label, name][keep])
                for name in PAGE_EFFECTS
            },
        )
    affected = changed.any(-1)
    distant = far.any(-1)
    nfar = int(distant.sum())
    counts = dict(
        changed_slots=int(changed.sum()),
        changed_blocks=int(affected.sum()),
        changed_documents=int(affected.any(-1).sum()),
        both_slots_changed_blocks=int(changed.all(-1).sum()),
        changed_without_far_blocks=int((affected & ~distant).sum()),
        far_slots=int(far.sum()),
        far_blocks=nfar,
        both_slots_far_blocks=int(far.all(-1).sum()),
        far_documents=int(distant.any(-1).sum()),
        lost_far_slots=int((far & changed).sum()),
        far_blocks_by_search=dict(FF=nfar, RF=nfar, FR=0, RR=0),
    )
    return dict(
        documents=count,
        blocks=count * 8,
        tokens=count * 256,
        cells=cells,
        contrasts=metrics,
        counts=counts,
        conditional=conditional,
    )


def summarize(loss, short, far, changed):
    """Report pointwise paired document intervals on the registered development panel.

    The two slot masks are [domain, document, block, slot]. Positive contrasts
    count as wins for the indicated intervention. Conditional effects divide by
    scored tokens in that subset, with whole documents resampled within domain.
    A draw with zero such tokens is omitted only from that subset's interval.
    """
    _require(isinstance(loss, dict) and tuple(loss) == CELLS, "expected ordered FF RF FR RR cells")
    for v in loss.values():
        _check(v, (4, 64, 8), np.float64)
    _check(short, (4, 64), np.float64)
    for flags in (far, changed):
        _check(flags, (4, 64, 8, 2), np.bool_)
    _require(changed[far].all(), "distant page retained by recent search")
    affected = changed.any(-1)
    for a, b in (("FF", "FR"), ("RF", "RR")):
        _require(
            np.array_equal(loss[a][~affected], loss[b][~affected]), "unaffected block sums differ"
        )
    with np.errstate(invalid="raise", over="raise", divide="raise"):
        docs, contrasts = _documents(loss, short, affected)
        samples, direct = _resample(docs, loss, short)
        overall = _group(
            docs, {k: v.sum(1) for k, v in samples.items()}, direct.mean(1), contrasts, far, changed
        )
        domains = {
            d: _group(
                {k: v[i] for k, v in docs.items()},
                {k: v[:, i] for k, v in samples.items()},
                direct[:, i],
                contrasts,
                far[i],
                changed[i],
            )
            for i, d in enumerate(DOMAINS)
        }
    return dict(
        seed=SEED,
        draws=DRAWS,
        primary=PRIMARY,
        units="nats per token",
        overall=overall,
        domains=domains,
        crosscheck=dict(primary=True, decomposition=True),
    )
