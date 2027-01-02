"""One optional earlier page for each interrupted suffix. Gate real input by the parent."""

from hashlib import sha256
import json
from pathlib import Path
import re

from interrupted import header as prior
from interrupted.verify import validate as verify_prior
from short_report_262 import require
from vote_state import stamp, wire

HERE = Path(__file__).resolve().parent
DESIGN = "d2011d4249e19234c34b1c8854630753bfe8a1125bade754553499e552254804"


def eligible(path, expected):
    """Require the published parent design and an externally pinned passing result."""
    require(type(expected) is str and re.fullmatch("[a-f0-9]{64}", expected)
            and not path.is_symlink() and path.is_file(), "expected a pinned result")
    data = path.read_bytes()
    require(sha256(data).hexdigest() == expected, "wrong parent aggregate")
    result = verify_prior(json.loads(data))
    require(wire(result) == data and result["comparison"]["decisions"]["advance"] is True,
            "parent did not qualify")
    return result


def header(expected):
    require(stamp(HERE/"DESIGN.md") == DESIGN and type(expected) is str
            and re.fullmatch("[a-f0-9]{64}", expected), "changed design or missing parent")
    modules = ("__init__", "select", "observe", "run", "report", "verify")
    return dict(version="prompt-route-v1", source=prior(), parent=expected, design=DESIGN,
                implementation=sha256(wire([stamp(HERE/(m+".py")) for m in modules])).hexdigest())
