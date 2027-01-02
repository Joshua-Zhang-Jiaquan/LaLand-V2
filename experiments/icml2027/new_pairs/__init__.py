"""Development evaluation of changes restricted to previously unseen bigrams."""

from hashlib import sha256
from math import log
from pathlib import Path

from interrupted import header as original
from interruption_repeats import parent
from short_report_262 import count, keys, near, number, require
from vote_state import DOMAINS, stamp, wire

from . import report

HERE = Path(__file__).resolve().parent
DESIGN = "fcbb27da718aa642e0625d6636b2b49885a3970dc9d5aedc0be33f70c1f8a2f7"
N = 61440
POSTS = 23 * 12284
COPY_BYTES = 4 * (23 * 12288 + POSTS)
TYPES = 248070 + 46


def header():
    old = parent()
    source = original()
    require(wire(old["source"]) == wire(source) and stamp(HERE/"DESIGN.md") == DESIGN,
            "source or hypothesis changed")
    names = ("__init__", "pooled", "unique", "state", "oracle", "report", "run")
    files = [HERE/(n+".py") for n in names]
    files.extend(HERE.parent/p for p in ("interruption_repeats/__init__.py",
                 "interrupted/product.py", "confirmation_training/binding.py",
                 "crossed_history/report.py"))
    return dict(version="new-pairs-v1", design=DESIGN, parent=source,
                implementation=sha256(wire([stamp(x) for x in files])).hexdigest())


def _work(w, effect):
    keys(w, ("peak_bytes", "total_bytes", "scanned", "peak", "eligible", "repeated",
             "on_repeat", "elsewhere", "strict_repeat", "lengths", "checks"))
    low = COPY_BYTES+TYPES
    peak = count(w["peak_bytes"], low+8*23*12287)
    total = count(w["total_bytes"], 240*peak)
    require(low*239+peak <= total and (peak-low) % 8 == (total-240*low) % 8 == 0,
            "impossible bank size")
    x = count(w["peak"], POSTS)
    scanned = count(w["scanned"], N*x)
    lengths = w["lengths"]
    require(type(lengths) is list and len(lengths) == 4
            and sum(count(t, N) for t in lengths) == N
            and (x == 0) == (lengths[0] == N)
            and max(0, N-lengths[0]-1)+x <= scanned <= x*(N-lengths[0]), "postings")
    seen = count(w["repeated"], N)
    count(w["eligible"], N-seen)
    count(w["strict_repeat"], 0)
    continued = number(w["on_repeat"])
    require(continued <= 1.e-12 and near(continued+number(w["elsewhere"]), effect),
            "invalid bigram decomposition")
    e = w["checks"]
    require(type(e) is list and len(e) == 5 and all(number(a, 0.) <= 2.e-9 for a in e[:4])
            and -256*effect <= number(e[-1], 0.)+2.e-9
            and e[-1] <= log(2.)+2.e-9, "failed likelihood check")


def validate(z):
    keys(z, ("source", "copy", "state", "work"))
    require(wire(z["source"]) == wire(header()), "protocol mismatch")
    old = parent()["comparison"]
    base = report.copy_check(z["copy"])
    state = report.state_check(z["state"])
    for b, s, o in zip([base, *base["splits"]], [state, *state["splits"]],
                       [old, *old["splits"]], strict=True):
        require(b["flagged"] == s["flagged"] == o["flagged"], "overlap changed")
        for k in ("recent", "base"):
            require(wire(b["levels"][k]) == wire(s["levels"][k]), "different shared forecast")
        for k in ("recent", "native"):
            a, d = s["levels"][k], o["levels"][k]
            require(near(a["mean"], d["mean"])
                    and all(near(a["by_domain"][i], d["by_domain"][i]) for i in DOMAINS),
                    "control changed")
    _work(z["work"], state["effects"]["base"]["mean"])
    return z
