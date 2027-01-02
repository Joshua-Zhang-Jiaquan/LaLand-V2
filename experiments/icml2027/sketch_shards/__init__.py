"""Checked private row cache for the registered bounded reader fit.

No directory discovery or automatic fallback. The caller supplies the trusted
input receipts and handles the private, immutable storage for every artifact.
"""

from hashlib import sha256
from io import BytesIO
import json
import re

import numpy as np

from sketch_index import VOCAB
from sketch_law import Batch
from sketch_trial.addresses import N
from sketch_trial.evaluate import summarize_controls
from sketch_trial.projection import require, Transform
from sketch_trial.training import (TRAIN, VALIDATION, TrainingRow, checksum, feedback_name,
                                   FITS, L2)

ARMS = ("L", "S", "F", "R")
FOLDS = ("S_even", "S_odd")
PANELS = ("LS", "FR")
DIGEST = re.compile("[0-9a-f]{64}")


def pack(value):
    return (json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))
            + "\n").encode()


def signature(value):
    return sha256(pack(value)).hexdigest()


def _digest(x):
    require(isinstance(x, str) and DIGEST.fullmatch(x), "expected a SHA-256 digest")
    return x


def transform_signature(t):
    require(isinstance(t, Transform), "wrong projection transform")
    return signature({k: sha256(getattr(t, k).astype("<f8", copy=False).tobytes()).hexdigest()
                      for k in ("center", "spread", "frequency")})


def requirements(i, stage, code, capture, transform, first=None):
    require(type(i) is int and i in TRAIN and stage in PANELS, "invalid fit input")
    fold = None
    if stage == "FR":
        name = feedback_name(i)
        require(first is not None and set(first) == set(FOLDS)
                and i not in FITS[name], "incorrect feedback fit")
        fold = {"source": name, "coefficients": checksum(first[name])}
    else:
        require(first is None, "unexpected feedback")
    return dict(index=i, stage=stage, code=_digest(code), capture=_digest(capture),
                transform=_digest(transform), fold=fold, schema=1)


def _validate(inputs, arm, row):
    i = inputs["index"]
    require(i == row.index and row.arm == arm and arm in inputs["stage"], "misbound row")
    row.validate()
    x = row.batch
    limit = {"L": 47, "S": 79, "F": 111, "R": 111}[arm]
    size = np.diff(x.ptr)
    require(size.min() >= 15 and size.max() <= limit and x.words.max() < VOCAB
            and row.y.min() >= 0 and row.y.max() < VOCAB, "invalid support")
    x._targets(row.y, row.logp)


def encode(inputs, rows, changed):
    stage = inputs["stage"]
    require(stage in PANELS and set(rows) == set(stage), "invalid proposal pair")
    require(type(changed) is int and 0 <= changed <= N and (stage == "FR" or not changed),
            "invalid count of revised codes")
    a, b = (rows[k] for k in stage)
    require(np.array_equal(a.y, b.y) and np.array_equal(a.logp, b.logp), "unpaired labels")
    arrays = dict(y=a.y, logp=a.logp)
    for arm in stage:
        row = rows[arm]
        _validate(inputs, arm, row)
        for name in ("ptr", "words", "logp", "X"):
            arrays[arm + "_" + name] = getattr(row.batch, name)
    arrays["parent"] = np.array(signature(inputs))
    arrays["changed"] = np.array(changed, np.int32)
    stream = BytesIO()
    np.savez(stream, **arrays)
    raw = stream.getvalue()
    note = dict(inputs=inputs, changed=changed, archive=sha256(raw).hexdigest(),
                candidates={a: len(rows[a].batch.words) for a in stage})
    return raw, note


def decode(raw, note, expected, arm):
    """Read one arm. The caller checks the sidecar digest against its receipt log."""
    stage = expected["stage"]
    require(type(raw) is bytes and sha256(raw).hexdigest() == note["archive"]
            and note["inputs"] == expected and expected["schema"] == 1
            and stage in PANELS and arm in tuple(stage), "shard does not match request")
    fields = ("ptr", "words", "logp", "X")
    schema = {"parent", "y", "logp", "changed"} | {a + "_" + f for a in stage for f in fields}
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        require(len(z.files) == len(schema) and set(z.files) == schema
                and str(z["parent"]) == signature(expected)
                and int(z["changed"]) == note["changed"], "record not bound to fit")
        x = Batch(*(z[arm + "_" + field] for field in fields))
        source = "" if expected["fold"] is None else expected["fold"]["source"]
        row = TrainingRow(expected["index"], arm, source, x, z["y"], z["logp"])
        require(len(x.words) == note["candidates"][arm], "changed support count")
        _validate(expected, arm, row)
    return row


def check_fit(name, theta, details, candidates):
    require(name in FITS and checksum(theta) == details["coefficients"]
            and details["rows"] == len(FITS[name]) and details["positions"] == N * len(FITS[name])
            and details["parameters"] == len(theta) and details["candidates"] == candidates
            and all(np.isfinite(x) for k, x in details.items() if k != "coefficients")
            and details["iterations"] >= 0 and details["evaluations"] >= 1
            and 0 <= details["adjusted"] <= details["positions"]
            and 0 <= details["maximum_adjustment"] <= 2.**-19, "invalid fit record")
    require(abs(details["penalized"] - .5*L2*(theta @ theta) - details["loss"]) <= 1e-14,
            "fit penalty drift")


def validation(index, scores, control, trace):
    """Summarize one reserved training validation row. No head selection."""
    require(type(index) is int and index in VALIDATION and set(scores) == set(ARMS)
            and control["answers"] == N, "wrong validation inputs")
    native = trace["pred"] == trace["y"]
    rows = {"native": (-trace["target"], native)}
    for k in ARMS:
        obs, flags = scores[k]
        require(np.array_equal(obs.pred == trace["y"], obs.hit)
                and np.array_equal(flags["repeated"], scores["L"][1]["repeated"])
                and np.array_equal(flags["reserved"], scores["L"][1]["reserved"])
                and not (flags["reserved"] & flags["offered"]).any(), "invalid predictions")
        rows[k] = obs.nll, obs.hit
    report = {}
    for k, (loss, hit) in rows.items():
        require(loss.shape == hit.shape == (N,) and hit.dtype == np.bool_
                and loss.dtype == np.float64 and np.isfinite(loss).all() and loss.min() >= 0.,
                "invalid scores")
        report[k] = dict(total_nll=float(loss.sum()), hits=int(hit.sum()),
                         wins=int((hit & ~native).sum()), regressions=int((native & ~hit).sum()))
    return dict(index=index, audit=control, scores=report)


def summarize(records):
    """No identifiers or individual outcomes returned."""
    require(tuple(r["index"] for r in records) == VALIDATION, "wrong validation order")
    n = N * len(VALIDATION)
    checks = summarize_controls([r["audit"] for r in records])
    require(checks["answers"] == n, "wrong validation size")
    totals = {}
    for k in ("native", *ARMS):
        sums = {f: sum(r["scores"][k][f] for r in records)
                for f in ("total_nll", "hits", "wins", "regressions")}
        require(0 <= sums["hits"] <= n and 0 <= sums["wins"] <= sums["hits"]
                and 0 <= sums["regressions"] <= n - sums["hits"], "invalid hit counts")
        totals[k] = dict(nll=sums.pop("total_nll")/n, accuracy=sums["hits"]/n, **sums)
        require(totals[k]["hits"] == totals["native"]["hits"] + sums["wins"]
                - sums["regressions"], "unbalanced hit changes")
    return dict(documents=len(VALIDATION), targets=n, readers=totals, controls=checks)
