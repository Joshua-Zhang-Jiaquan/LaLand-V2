"""Fit both rules on identical observations. Open OUT only after two verified reproductions."""

from hashlib import sha256
import json
import os
import stat

from . import core, packets, summary
from .core import require


def observe(fit, reader, items):
    obs = fit.gate.observe(reader, items)
    valid = fit.gate.checked(obs.features, obs.top).tolist()
    ids = obs.top.tolist()
    require([core.complete(row) for row in ids] == valid, "different eligibility")
    keys = [core.vector(x) for x in obs.features.tolist()]
    return obs, keys, ids, valid


def labels(fit, obs, ids, batch):
    truth = [r[1].tolist() for r in batch]
    matched = [summary.correct(y, target) for y, target in zip(ids, truth, strict=True)]
    oracle = fit.prior.correct(obs.top, fit.torch.tensor(truth)).tolist()
    require(oracle == matched, "different answer length or labels")
    return matched, sum(y >= 0 for row in truth for y in row)


def feature_rows(root, reader, fit):
    samples = []
    linked = plain = label_count = 0
    for batch in packets.linked(root, "fit", fit):
        obs, keys, ids, valid = observe(fit, reader, [r[0]["protected"] for r in batch])
        correct, n = labels(fit, obs, ids, batch)
        label_count += n
        for row, key, complete, positive in zip(batch, keys, valid, correct, strict=True):
            require(bool(row[3]) == (linked % 16 == 0), "wrong linked order")
            if complete:
                samples.append((key, positive, linked // 16))
            linked += 1
    require(label_count == packets.label_total("fit"), "FIT labels")
    size = len(samples)
    for items in packets.ordinary(root, "fit", fit):
        _, keys, _, valid = observe(fit, reader, items)
        for key, complete in zip(keys, valid, strict=True):
            if complete:
                samples.append((key, False, 1024 + plain // 8))
            plain += 1
    require(linked == 16384 and plain == 24576, "incomplete FIT")
    return samples, dict(
        linked=linked,
        labels=label_count,
        linked_complete=size,
        plain=plain,
        plain_complete=len(samples) - size,
        positive=sum(z[1] for z in samples),
    )


def score(fit, reader, items, model):
    """Score raw features before consuming any truth or task data."""
    obs, keys, ids, valid = observe(fit, reader, items)
    scores = [model.score(k, v) for k, v in zip(keys, valid, strict=True)]
    logits = fit.gate.scores(obs, list(model.weights)).tolist()
    require(
        logits == [v.affine if v is not None else fit.gate.FLOOR for v in scores],
        "different affine score",
    )
    return scores, keys, obs, ids


def ordinary(root, reader, fit, role, model):
    require(role in ("cal", "out"), "invalid natural scoring role")
    stream = []
    features = []
    for items in packets.ordinary(root, role, fit):
        values, keys, _, _ = score(fit, reader, items, model)
        features.extend(keys)
        stream.extend(values)
    require(len(stream) == 49152, "incomplete ordinary sweep")
    return [stream[j : j + 16] for j in range(0, len(stream), 16)], features


def learn(root, reader, fit, identity):
    manifest = packets.audit(root, fit, frozen=False)
    rows, totals = feature_rows(root, reader, fit)
    records = core.count(rows)
    x = fit.torch.tensor([list(k) for k, _, _ in rows], dtype=fit.torch.int64)
    y = fit.torch.tensor([p for _, p, _ in rows], dtype=fit.torch.bool)
    weights = fit.gate.coefficients(x, y)
    model = core.Model(weights, records)
    print("FIT verified", flush=True)
    panel, keys = ordinary(root, reader, fit, "cal", model)
    cutoff, rank = core.calibrate(panel)
    table = fit.torch.tensor(
        [[fit.gate.FLOOR if z is None else z.affine for z in doc] for doc in panel],
        dtype=fit.torch.int64,
    ).reshape(3072, 2, 8)
    require(fit.gate.threshold(table) == cutoff.affine, "different logistic calibration")
    require(
        rank == core.replay_ordinary(panel, keys, model, cutoff), "independent rank or ties changed"
    )
    return dict(
        source=identity,
        manifest=manifest,
        totals=totals,
        weights=weights,
        records=records,
        threshold=cutoff.save(),
        calibration=rank,
    )


def frozen(a, b, pin, fit, identity, root):
    for path in (a, b):
        require(
            path.resolve() == path
            and path.is_file()
            and not path.is_relative_to(root)
            and not path.is_relative_to(packets.ROOT),
            "untrusted fit location",
        )
        info = path.stat()
        require(
            info.st_uid == os.geteuid()
            and not stat.S_IMODE(info.st_mode) & 0o077
            and info.st_nlink == 1
            and 0 < info.st_size < 16 * (1 << 20),
            "wrong file size, ownership or permissions",
        )
    require(not a.samefile(b), "two processes required")
    raw = a.read_bytes()
    require(sha256(raw).hexdigest() == pin and b.read_bytes() == raw, "fit discrepancy")
    state = json.loads(raw)
    require(
        set(state)
        == {"source", "manifest", "totals", "weights", "records", "threshold", "calibration"}
        and state["source"] == identity,
        "source or fit version mismatch",
    )
    stats = state["totals"]
    model = core.Model(state["weights"], state["records"])
    gate = core.Cutoff.load(state["threshold"])
    require(
        stats["linked"] == 16384
        and stats["plain"] == 24576
        and sum(k[0] for k in model.table.values()) == stats["positive"]
        and sum(k[1] for k in model.table.values())
        == stats["linked_complete"] + stats["plain_complete"]
        and all(0 <= state["calibration"][k]["above"] <= 2 for k in core.RULES)
        and gate.public_counts()
        == {k + "_above_neutral": state["calibration"][k]["above_neutral"] for k in core.RULES},
        "FIT or CAL totals changed",
    )
    return state, model, gate


def evaluate(root, reader, fit, identity, first, repeat, pin):
    state, model, gate = frozen(first, repeat, pin, fit, identity, root)
    require(
        packets.audit(root, fit, frozen=False) == state["manifest"], "changed FIT or CAL inputs"
    )
    manifest = packets.audit(root, fit, frozen=True)
    linked = []
    label_count = 0
    for batch in packets.linked(root, "out", fit):
        scores, keys, obs, ids = score(fit, reader, [r[0]["protected"] for r in batch], model)
        decisions = [gate.choose(s) for s in scores]
        for key, s in zip(keys, scores, strict=True):
            core.signs(key, s, model, gate)
        correct, n = labels(fit, obs, ids, batch)
        label_count += n
        linked.extend(
            summary.Answer(r[2], r[3], k, s, d, c)
            for r, k, s, d, c in zip(batch, keys, scores, decisions, correct, strict=True)
        )
    answers = summary.answers(linked)
    require(label_count == packets.label_total("out"), "OUT labels")
    panel, keys = ordinary(root, reader, fit, "out", model)
    counts = core.replay_ordinary(panel, keys, model, gate)
    plain = summary.ordinary(panel, gate)
    require(
        all(plain["activated_union"][r] == counts[r]["above"] for r in core.RULES),
        "OUT union mismatch",
    )
    require(
        frozen(first, repeat, pin, fit, identity, root)[0] == state, "fit changed during replay"
    )
    return dict(
        split="training",
        exploratory=True,
        eligible_for_nomination=False,
        source=identity,
        inventory=manifest,
        private_fit_sha256=pin,
        fit=state["totals"],
        calibration=state["calibration"],
        table=dict(keys=len(model.table), packed_lookup_bytes=20 * len(model.table)),
        linked=answers,
        labels=label_count,
        ordinary=plain,
    )
