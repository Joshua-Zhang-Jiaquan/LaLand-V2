"""Verify all three common decoder cells before admitting a private pair."""

from base64 import b64decode, b64encode
import math
import numpy as np

from aged_linear.records import AUDITS, SHAPE, TOLERANCE, COUNTS, LIMITS, encode
from restart_audit import check

FLAGS = ("verified_primary", "verified_pages")
KEEP = (0, 1, 3)


def certify(record):
    check(
        type(record) is dict
        and set(record) == set(FLAGS + COUNTS + LIMITS)
        and all(record[k] is True for k in FLAGS)
        and all(type(record[k]) is int for k in COUNTS)
        and [record[k] for k in COUNTS] == [1, 98000, 130992]
        and all(type(record[k]) is float and math.isfinite(record[k]) for k in LIMITS)
        and 0 < record["mass_min"] <= record["mass_max"]
        and record["split_max_abs"] >= 0
        and 0 <= record["split_max_scaled"] <= TOLERANCE,
        "crossed count audit",
    )


def decode(j, row, prior, previous):
    check(
        type(j) is int
        and 0 <= j < 36
        and type(row) is dict
        and set(row) == {"index", "nll", "audits"}
        and type(row["index"]) is int
        and row["index"] == j
        and type(row["nll"]) is str
        and len(row["nll"]) == 43692,
        "wrong pair or payload",
    )
    payload = b64decode(row["nll"], validate=True)
    check(b64encode(payload).decode("ascii") == row["nll"], "noncanonical pair")
    data = np.frombuffer(payload, dtype="<f4").reshape(SHAPE)
    check(np.isfinite(data).all() and data.min() >= 0, "invalid loss")
    anchor = prior[0]
    check(
        anchor.shape == (2, 18, 8, 32)
        and anchor.dtype == np.float32
        and previous.shape == SHAPE
        and previous.dtype == np.float32,
        "wrong parent shape",
    )
    for exchange, pos in enumerate((8, 15)):
        check(
            data[:, exchange, 0].tobytes() == anchor[:, pos : pos + 2].tobytes(),
            "source likelihood changed",
        )
    check(
        data[:, :, KEEP].tobytes() == previous[:, :, KEEP].tobytes(),
        "age comparison mismatch",
    )
    audits = row["audits"]
    check(
        type(audits) is list and len(audits) == (4 if j in AUDITS else 0),
        "missing audits",
    )
    for item in audits:
        certify(item)
    return data, audits
