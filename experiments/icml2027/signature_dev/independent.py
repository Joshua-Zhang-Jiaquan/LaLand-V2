"""Reconstruct development switches without the fitted gate or shared summary helpers."""

from hashlib import sha256

import numpy as np


def _need(ok, reason):
    if not ok:
        raise ValueError(reason)


def _decider(state):
    """Compile the two strict integer comparisons from the authenticated training fit."""
    weights = state["weights"]
    cutoff = state["threshold"]
    a = cutoff["affine"]
    p, q = cutoff["lookup"]
    _need(
        len(weights) == 17
        and all(type(x) is int for x in (*weights, a, p, q))
        and a >= 0
        and 0 < p < q <= 2 * p,
        "invalid serialized rule",
    )
    accepted, seen = set(), set()
    for encoded, hits, count, _ in state["records"]:
        key = bytes.fromhex(encoded)
        _need(
            len(key) == 16
            and key not in seen
            and type(hits) is type(count) is int
            and 0 <= hits <= count
            and count > 0,
            "invalid lookup record",
        )
        seen.add(key)
        if (hits + 1) * q > (count + 2) * p:
            accepted.add(key)

    def decide(features, ids):
        _need(
            len(features) == 16
            and all(type(v) is int and 0 <= v <= 16 for v in features)
            and features[-1] <= 1
            and len(ids) == 4
            and all(type(x) is int and -1 <= x < 248070 for x in ids),
            "invalid pre-decision observation",
        )
        if -1 in ids:
            return 0
        value = sum(x * w for x, w in zip([1, *features], weights, strict=True))
        # Unseen signatures score 1/2, never strictly above the threshold.
        return int(value > a) + 2 * int(bytes(features) in accepted)

    return decide


def _pair(index, prefix):
    """Read only the new clean suffix and gather the protected historical pages directly."""
    start = 16 * index.size
    _need(prefix.ndim == 1 and start < len(prefix) and len(prefix) % 32 == 0, "wrong prefix")
    route = index.extend(prefix[start:]).compare_routes()
    a, b = route.protected
    pages = prefix.reshape(-1, 16)
    _need(
        a == route.lexical[0] and a != b and 0 <= min(a, b) <= max(a, b) < len(pages) - 1,
        "nonhistorical or unstable retrieval",
    )
    item = (
        pages[-1].astype(np.int64),
        pages[[a, b]].astype(np.int64),
        np.array([a, b], dtype=np.int64),
    )
    return item, int(b != route.lexical[1])


def _score(observation, saved, target):
    """Only a finished decision can access the outcome or scored reply width."""
    bits, ids, both, changed = observation
    _need(
        saved["use_both"] == both
        and saved["changed_companion"] == changed
        and saved["tokens"] == len(target) in (3, 4)
        and saved["addressed"] == int(np.array_equal(ids[: len(target)], target)),
        "protected packet binding changed",
    )
    n, m = saved["native"]["exact"], saved["mixed"]["exact"]
    _need(type(n) is type(m) is int and n in (0, 1) and m in (0, 1), "invalid exact scores")
    return bits, m if bits & 1 else n, m if bits & 2 else n


def _summary(rows):
    return dict(
        affine=sum(bool(b & 1) for b, _, _ in rows),
        lookup=sum(bool(b & 2) for b, _, _ in rows),
        affine_exact=sum(a for _, a, _ in rows),
        lookup_exact=sum(t for _, _, t in rows),
        wins=sum(t > a for _, a, t in rows),
        losses=sum(t < a for _, a, t in rows),
    )


def _interval(groups):
    """Draw whole document differences directly, one language/task stratum at a time."""
    _need(len(groups) == 8 and all(len(g) == 4 for g in groups), "unbalanced strata")
    rng = np.random.Generator(np.random.PCG64(20261229))
    draws = np.zeros(10000, dtype=np.int64)
    for group in groups:
        picks = rng.integers(0, 4, size=(10000, 4))
        draws += np.asarray(group)[picks].sum(axis=1)
    return np.quantile(draws / 512, [0.025, 0.975], method="linear").tolist()


def _aggregate(stream, protected, linked, panel, fresh):
    groups = {(l, t): [] for l in linked.LANGUAGES for t in linked.TASKS}
    questions, singles = [], []
    expected = ["linked"] * 32 + ["single"] * 40
    for (kind, args), label in zip(stream, expected, strict=True):
        _need(kind == label, "wrong presentation order")
        if kind == "linked":
            info, tokens, annotations = args
            doc = protected["linked"][len(questions) // 16]
            _need(
                info == {k: v for k, v in doc.items() if k != "answers"}
                and len(annotations) == len(doc["answers"]) == 16,
                "wrong linked document",
            )
            read = fresh()
            delta = 0
            for ann, saved in zip(annotations, doc["answers"], strict=True):
                cut, end = ann["answer"]
                result = _score(read(tokens[:cut]), saved, tokens[cut:end])
                questions.append(result)
                delta += result[2] - result[1]
            del read
            groups[info["domain"], info["task"]].append(delta)
        else:
            identity, prefixes, labels = panel.inputs(*args)
            trial = protected["single"][len(singles) // 6]
            _need(
                identity == trial["identity"] and set(trial["scores"]) == set(panel.CONDITIONS),
                "wrong single trial",
            )
            for name, prefix, target in zip(panel.CONDITIONS, prefixes, labels, strict=True):
                singles.append(_score(fresh()(prefix), trial["scores"][name], target))
    _need(
        len(questions) == 512
        and len(singles) == 240
        and len(protected["linked"]) == 32
        and len(protected["single"]) == 40,
        "incomplete protected packet",
    )
    return dict(
        switch_sha256=sha256(bytes(b for b, _, _ in questions + singles)).hexdigest(),
        linked=_summary(questions),
        single=_summary(singles),
        estimate=sum(t - a for _, a, t in questions) / 512,
        ci95=_interval(list(groups.values())),
    )


def recompute(root, reader, state, protected):
    """Compare locally with the verified protected packet. Keep the switch digest private."""
    from chain_dev import mix
    from chain_transfer.audit import independent_features
    from content_reader import panel
    from evaluation import linked
    from shared_dev.protocol import inputs

    decide = _decider(state)

    def fresh():
        index = mix.ConditionalIndex()

        def read(prefix):
            item, changed = _pair(index, prefix)
            features = independent_features(mix.collect([item]))[0].tolist()
            _, proposed, support = reader.address([item])
            ids = proposed[0].tolist()
            return decide(features, ids), ids, int(support.item()), changed

        return read

    return _aggregate(inputs(root, "generation"), protected, linked, panel, fresh)
