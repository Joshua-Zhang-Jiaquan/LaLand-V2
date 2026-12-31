"""Authenticate the matched shape, the prior request and all CPU measurements."""

from copy import deepcopy
from pathlib import Path

import attention_numerics as numerical
import prepared_time as prior
from prepared_time.stats import summarize
from restart_audit import check, digest, file_hash, read

HERE = Path(__file__).resolve().parent
DESIGN = "47a2b960996c641d51a3848dd42f6b3cf51646b4d43a18ff679addf835968ece"
PARENT = "58c3dead749e14e84f32ff9cf9de6101aee6edcbcf06fb507a354bae12c6cf93"
EVIDENCE = "fbd036bdda22bf7c42765e3e9eb8c7db895ab61b9d4a2e851735045b89ba52d8"


def files():
    return prior.files() | numerical.sources() | {
        "aligned_time/" + name: file_hash(HERE / name) for name in
        ("__init__.py", "run.py", "session.py")
    }


def baseline():
    check(file_hash(HERE / "DESIGN.md") == DESIGN, "changed design")
    measurements = numerical.validate(
        read(HERE.parent / "attention_numerics/trained-11394.json", EVIDENCE)
    )
    for trial in measurements.values():
        item = trial["both"]
        check(item["first"] == {"equal": 64} and item["intact"] == item["candidate"]
              and item["scores"]["different_logits"] == 0
              and item["scores"]["changed_decisions"] == 0, "reference drift")
    data = read(HERE.parent / "prepared_time/trained-11394.json", PARENT)
    prior.verify(data)
    refs, fixtures = prior.baseline()
    references = deepcopy(refs)
    references["D"]["observed"] = deepcopy(refs["C"]["observed"])
    return references, fixtures, data["audit"]


def audit_checks(data, refs, comparison):
    layout = prior.check_audit(data, refs)
    for label, paired in data.items():
        required = comparison[label]["AC"]
        for pair in ("AC", "BD"):
            record = paired[pair]
            check(record["common"]["observed"] == required["common"]["observed"]
                  and all(h == required["traces"]["A"] for h in record["traces"].values()),
                  "decoder disagreement")
    return layout


def check_free(d):
    check(set(d) == {"repeat", "clean"}, "missing generated requests")
    for cases in d.values():
        check(set(cases) == {"A", "D"} and cases["A"] == cases["D"], "changed free decisions")
        r = cases["A"]
        check(set(r) == {"signature", "ids", "decisions", "queries", "cursor"}
              and r["decisions"] == 64 and r["cursor"] == 130880 and r["queries"] == 4
              and all(type(r[k]) is str and len(r[k]) == 64 and set(r[k]) <= set("0123456789abcdef")
                      for k in ("signature", "ids")), "invalid generation trace")


def verify(d):
    refs, inputs, known = baseline()
    check(d["version"] == "aligned-131k-v1" and d["parent"] == PARENT and d["prior_shape"] == EVIDENCE
          and d["inputs"] == inputs and d["files"] == files() and d["design"] == DESIGN
          and d["checkpoint"] == prior.CHECKPOINT and d["step"] == 11394
          and d["device"] == "cpu" and d["precision"] == "BF16" and d["split"] == "generated"
          and d["seed"] == 42 and d["threads"] == d["batch"] == 1, "wrong study")
    layout = audit_checks(d["audit"], refs, known)
    check_free(d["free"])
    calculated = summarize(d["trials"], refs)
    check(digest(calculated) == digest(d["report"]), "clock comparison changed")
    return calculated, layout
