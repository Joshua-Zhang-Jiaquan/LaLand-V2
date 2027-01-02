"""Frozen inputs to the aggregate, split from the private scorer."""
from hashlib import sha256
from . import ANCHOR, HERE, PROTOCOL, SHARED, VERSION, check, frozen, pin

RUNTIME = """
ordinary_backoff/__init__ ordinary_backoff/identity ordinary_backoff/score
ordinary_backoff/stats ordinary_backoff/run
ordinary_terms/__init__ ordinary_terms/archive ordinary_terms/capture ordinary_terms/source
endpoint_correction/__init__ endpoint_correction/capture endpoint_correction/stats
shared_stages/capture shared_text/__init__ shared_overlay/capture backoff_shared/score
backoff_state/__init__ backoff_state/lookup backoff_state/reference
copy_path/__init__ copy_path/reference suffix_cache/engine suffix_cache/index suffix_cache/oracle
confirmation_training/binding
""".split()


def code():
    h = sha256()
    for part in RUNTIME:
        path = HERE.parent / (part+".py")
        check(not path.is_symlink() and path.is_file(), "missing scorer")
        h.update(part.encode()+b"\0"+sha256(path.read_bytes()).digest())
    return h.hexdigest()


def header(receipt):
    old = frozen()
    check(pin(receipt) and receipt not in (ANCHOR, SHARED, old["receipt"]), "invalid term receipt")
    return dict(version=VERSION, design=PROTOCOL, implementation=code(), parent=ANCHOR,
                private_endpoint=old["receipt"], terms=receipt, earlier=SHARED,
                checkpoint=old["header"]["checkpoint"], arm="F2", positions=10**10,
                step=11778, seed=42, split="development", units="nats per target",
                source_count=256, excluded=16, documents=240, pairs=120,
                targets=61440, draws=10000, selection=False)
