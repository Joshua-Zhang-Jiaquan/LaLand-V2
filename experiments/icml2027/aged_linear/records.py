"""Private measurements, pinned alignment and independent replay checks."""

from base64 import b64decode, b64encode
import math
import numpy as np
from restart_audit import check

AUDITS = (0, 3)
SHAPE = (2, 2, 4, 2, 8, 32)
TOLERANCE = 64 * float(np.finfo(np.float32).eps)
FLAGS = ("verified_primary", "verified_pages", "reset_invariant")
COUNTS = ("mutations_checked", "background_min", "background_max")
LIMITS = ("mass_min", "mass_max", "split_max_abs", "split_max_scaled")


def certify(a):
    check(type(a) is dict and set(a) == set(FLAGS + COUNTS + LIMITS)
          and all(a[k] is True for k in FLAGS)
          and all(type(a[k]) is int for k in COUNTS)
          and [a[k] for k in COUNTS] == [1, 65232, 130992]
          and all(type(a[k]) is float and math.isfinite(a[k]) for k in LIMITS)
          and 0 < a["mass_min"] <= a["mass_max"] and a["split_max_abs"] >= 0
          and 0 <= a["split_max_scaled"] <= TOLERANCE, "invalid intervention audit")


def encode(j, raw, audits):
    check(raw.shape == SHAPE and raw.dtype == np.float32, "wrong panel")
    return dict(index=j, nll=b64encode(raw.astype("<f4", copy=False).tobytes()).decode("ascii"),
                audits=audits)


def decode(j, row, prior):
    check(type(row) is dict and set(row) == {"index", "nll", "audits"}
          and type(row["index"]) is int and row["index"] == j and 0 <= j < 36
          and type(row["nll"]) is str and len(row["nll"]) == 43692,
          "incorrect private measurement")
    content = b64decode(row["nll"], validate=True)
    check(b64encode(content).decode("ascii") == row["nll"], "noncanonical payload")
    raw = np.frombuffer(content, dtype="<f4").reshape(SHAPE)
    check(np.isfinite(raw).all() and raw.min() >= 0
          and raw[:, 0, 2].tobytes() == raw[:, 1, 2].tobytes(), "invalid NLL or reset")
    old = prior[0]
    check(old.shape == (2, 18, 8, 32) and old.dtype == np.float32, "wrong source panel")
    for swap, i in enumerate((8, 15)):
        check(raw[:, swap, 0].tobytes() == old[:, i:i+2].tobytes(),
              "full intervention differs from the original recent-address controls")
    audits = row["audits"]
    check(type(audits) is list and len(audits) == (4 if j in AUDITS else 0),
          "missing checks")
    for a in audits:
        certify(a)
    return raw, audits
