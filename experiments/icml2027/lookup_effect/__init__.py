"""Paired effects of index history under three already evaluated policies."""
from hashlib import sha256
from pathlib import Path

from calibrated_cache.schema import HERE as BASE
from calibrated_cache.table import verify
from ordinary_backoff import SOURCES, check, read

HERE = Path(__file__).resolve().parent
PARENT = "f2f49014a4770d95ebe93e77769615b147dc41bf91c1f8d18573968eb5add947"
PROTOCOL = "531ce32eb32ddcf89ca1581b6835ac3956bebd2e299fed9b7f634753f96a4899"
POLICIES = {
    "A": ("adaptive4","intact","exchange"),
    "C": ("calibrated4","calibrated16","calibrated_exchange"),
    "F": ("constant4","constant16","constant_exchange"),
}


def contrasts(x):
    """Accept scalar or NumPy columns, preserving pairs and signs."""
    out = {}
    for role,j in (("crop",0),("swap",2)):
        terms = {key:x[names[j]]-x[names[1]] for key,names in POLICIES.items()}
        for i,z in terms.items():
            out[f"{role} {i}"] = z
        for i in ("A","F"):
            out[f"{role} C minus {i}"] = terms["C"]-terms[i]
    for i in ("F","A"):
        out[f"intact {i} minus C"] = x[POLICIES[i][1]]-x["calibrated16"]
    return out


def parent():
    check(sha256((HERE/"DESIGN.md").read_bytes()).hexdigest()==PROTOCOL,"wrong protocol")
    return verify(read(BASE/"result.json",PARENT))


def meta():
    source = [HERE/file for file in ("__init__.py","run.py","table.py")]
    return dict(version="lookup-effect-v1",parent=PARENT,protocol=PROTOCOL,seed=42,
                implementation=sha256(b"\0".join(f.read_bytes() for f in source)).hexdigest(),
                split="development",documents=240,targets=61440,pairs=120,
                draws=10000,units="nats per target",selection=False)
