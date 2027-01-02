"""Scope and dual approvals for the training-source diagnostic. Standard library only."""
from pathlib import Path
import os
import stat

from first_latency import provenance
from restart_audit import check, digest, file_hash, read
from tail_scope import valid
from tail_scope import qualify

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROTOCOL = "153829470057f7e79b3c43a8bc609c1598eef2b1bbc48637888df9da362f669c"
ARCHIVE = ("bind.json",) + tuple(f"doc-{i:02}.json" for i in range(40))
FILES = ("confirmation_training/binding.py","window_gain/__init__.py",
         "ordinary_terms/archive.py","shared_stages/capture.py","shared_overlay/capture.py",
         "distant_sums/custody.py","distant_sums/reader.py","shared_text/reader_restart.py",
         "endpoint_correction/score.py","historical_reader/files.json")
PACKAGES = ("distant_opening","distant_effect","distant_votes","backoff_state","copy_path",
            "dual_history","short_reader_262","suffix_cache","tail_scope","tail_filter")


def implementation():
    check(file_hash(HERE/"DESIGN.md") == PROTOCOL == qualify.PLAN, "changed rule")
    names = {name for name in FILES}
    for folder in PACKAGES:
        names.update(p.relative_to(ROOT).as_posix() for p in (ROOT/folder).glob("*.py"))
    return digest({path:file_hash(ROOT/path) for path in sorted(names)})


def approvals(a,b,expected):
    check(valid(expected), "no qualification")
    check(a.resolve(strict=True) == a and b.resolve(strict=True) == b and not a.samefile(b),
          "two distinct source passes required")
    approved = qualify.require_approval(expected)
    for path in (a,b):
        st = path.lstat()
        check(stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid() and st.st_nlink == 1
              and 0 < st.st_size < 4096 and st.st_mode & 0o077 == 0, "unsafe private approval")
        check(read(path,expected) == approved, "changed qualification")
    return approved


def controls(approved, expected):
    check(qualify.verify(approved) == qualify.require_approval(expected), "ineligible inputs")
    upstream = provenance()
    return dict(version="distant-projection-v1", source=implementation(), protocol=PROTOCOL,
                inputs=approved["inputs"], qualification=expected, reader=digest(upstream),
                seed=42, step=11778, positions=10**10, arm="F2", checkpoint=upstream["checkpoint"],
                crop=3840, count=40, targets=256, precision=upstream["precision"])


def pins(header, receipt):
    check(valid(receipt), "incomplete receipt")
    return dict(protocol=header["protocol"], source=header["source"],
                numerical=digest({k:header[k] for k in ("reader","step","seed","positions","crop",
                                                        "precision","targets","count","arm")}),
                inputs=header["inputs"], capture=receipt, checkpoint=header["checkpoint"],
                parent=header["qualification"])
