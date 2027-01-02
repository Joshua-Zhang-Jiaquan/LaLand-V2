"""A pinned comparison of three neural readers under the same causal sparse rule."""
from hashlib import sha256
from pathlib import Path

from ordinary_backoff import SOURCES, check, pin, read, wire
from repeat_contribution import PARENT, parent
from repeat_contribution.table import verify as previous_verify

HERE = Path(__file__).resolve().parent
DESIGN = "cc4ef3b47a95a1b7ca60095f606bc123212073f16dc1bf71c09dabc00e48d6c5"
REPEATS = "ac924d1ba670b690631fb1a369d8611eafd5c552d65f203599e98c57c4eabe12"
ONE = "7e3fb91ec26cf6b39e3aaeac33ddee833eebb058dc3929f1d0667b0513218dc0"
READERS = ("O", "B", "L")
VIEWS = {"native4":"native4", "adaptive4":"adaptive4", "adaptive16":"intact"}
# Indices of left, right and relative denominator. Positive means lower loss on right.
PAIRS = {"equal_reads":(0,1,0), "extra_read":(1,2,2), "both":(0,2,0)}
DRAWS = 10_000
MARGIN = 0.10


def inputs():
    check(sha256((HERE/"DESIGN.md").read_bytes()).hexdigest()==DESIGN, "changed protocol")
    old = parent()
    counts = previous_verify(read(HERE.parent/"repeat_contribution/result.json",REPEATS))
    check(counts["terms"]==old["terms"] and counts["parent"]==PARENT, "different postings")
    return old,counts


def header(one, converted):
    old,_ = inputs()
    check(pin(one) and pin(converted) and len({one,converted,old["terms"]})==3,
          "missing or reused receipts")
    read(HERE.parent/"first_read/evidence/F1.json",ONE)
    root = HERE.parent
    code = {}
    for pkg in ("single_terms","single_backoff"):
        paths = sorted((root/pkg).glob("*.py"))
        check(any(x.name=="capture.py" for x in paths) if pkg=="single_terms" else
              all((root/pkg/p).is_file() for p in ("run.py","stats.py","table.py")), "missing code")
        for p in paths:
            check(not p.is_symlink(), "redirected code")
            code[str(p.relative_to(root))] = sha256(p.read_bytes()).hexdigest()
    code["repeat_contribution/measure.py"] = sha256(
        (root/"repeat_contribution/measure.py").read_bytes()).hexdigest()
    return dict(version="adaptive-one-read-v1", protocol=DESIGN, ordinary=PARENT,
                repeats=REPEATS, first=ONE, code=sha256(wire(code)).hexdigest(),
                receipts=dict(O=one,B=converted,L=old["terms"]),
                step=11778, positions=10**10, seed=42, draws=DRAWS, split="development",
                documents=240, pairs=120, targets=61440, selection=False, margin_percent=MARGIN)


def decide(cells):
    primary = cells["adaptive16"]["effects"]
    a,b = (primary[k] for k in ("equal_reads","extra_read"))
    def usable(x):
        return x["varied"] and x["percent_ci95"] is not None
    if not (usable(a) and usable(b)):
        return dict(evaluable=False,equal_reads=None,within_margin=None,both=None)
    gain = a["percent_ci95"][0] > 0.
    accept = b["percent_ci95"][1] < MARGIN
    return dict(evaluable=True,equal_reads=gain,within_margin=accept,both=gain and accept)
