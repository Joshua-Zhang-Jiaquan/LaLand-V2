"""Verify the public matched F2 records and both interval families."""

from copy import deepcopy
from hashlib import sha256
import json
from math import isfinite
import re

from history_profile import GROUPS
from history_profile.verify import bands, close
from refinement_trial import render as main_table
from width_trial import _DOMAINS, _check, _positive

from . import HERE, READERS, WIDTHS, compare, profile, verify

PRIMARY = HERE.parent / "refinement_trial"
TRIAL = "5b1511039a96a741f35a3d6a7d97e5d2f28aa3fd97b9e6dc91b101c77a4aa868"
SWITCH = "f7aaa9cc5baa31ddfd1ea465aeeb18c12ddfd85940457aa8c364cbf2d88a7084"
SCOPE = "edb45304a9403eff16679e68e0645acda8d0875647c8179f4d1effa3c20ab4d8"
CAPTURE = "323feaece8fa0faf5388d1c9474c6f5a593bf57e2a5774acb704a74cf0d412b8"


def digest(data):
    return sha256(json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True,
                             separators=(",", ":")).encode()).hexdigest()


def standard_table(primary):
    # The registered renderer follows data-column insertion order. Restore the
    # design order explicitly after reading an alphabetized JSON file.
    p = deepcopy(primary)
    for r in p["losses"]:
        r["domains"] = {key: r["domains"][key] for key in _DOMAINS}
    return main_table(p).rstrip()+"\n"


def projection(mode, width):
    passes = width + 2
    return dict(mode=mode, calls=passes, query_calls=passes*(2 if mode == "intact" else 1),
                blocks=width*32 + 8)


def check_guards(main, extra):
    ref = profile()
    for record in (main, extra):
        for key in ("linked_targets", "panel_digest"):
            _check(record[key] == ref[key], "mismatched text or target identity")
        for name, value in record["pins"].items():
            path = (HERE.parent / name).resolve()
            _check(path.is_relative_to(HERE.parent) and sha256(path.read_bytes()).hexdigest() == value,
                   "changed study code")
    _check(main["pins"]["refinement_trial/DESIGN.md"] == TRIAL and
           extra["pins"]["query_profile/DESIGN.md"] == SCOPE
           and extra["pins"]["refinement_trial/switch.py"] == SWITCH, "changed protocol")
    _check((main["model_step"], main["seed"], main["split"], main["positions"]) ==
           (11778, 42, "development", 10**10), "wrong checkpoint")
    previous = json.loads((HERE.parent/"history_profile"/"result.json").read_bytes())
    _check(main["archive"] == previous["archive"] and
           previous["receipt_hashes"] == ref["receipt_hashes"], "wrong previous archive")
    shared = main["receipt_hashes"]
    _check(set(shared) == {f"{m}-{w}" for m in ("F2", "F2single") for w in (4, 16)},
           "incomplete score records")
    for w in WIDTHS:
        _check(shared[f"F2-{w}"] == ref["receipt_hashes"][f"F2-{w}"], "wrong intact reader")
    _check(extra["input_receipts"] == {**ref["receipt_hashes"], **shared} and
           all(re.fullmatch("[a-f0-9]{64}", a) for a in shared.values()) and
           len(set(extra["input_receipts"].values())) == 6, "wrong input receipts")
    _check(extra["primary_digest"] == digest(main["intervention"]), "changed primary")
    expected = [dict(width=w, identity=projection("intact", w),
                     alternate=projection("disabled", w), single=projection("single", w))
                for w in WIDTHS]
    _check(extra["guards"] == dict(script=CAPTURE, switch=SWITCH, windows=128, mutated=128,
                                   widths=expected), "projection checks missing")


def main_checks(q, levels, detail):
    bands(q, 12, 0)
    layout = [(m, w, k) for m, w, k in levels if m != "F1"]
    _check(layout == [(r["mode"], r["width"], r["reader"]) for r in q["losses"]],
           "incorrect primary coverage")
    for row, view in zip(q["losses"], layout, strict=True):
        compare(row, levels[view])
    for i, e in enumerate(q["effects"]):
        w = WIDTHS[i//6]
        j = i%6
        k = READERS[j] if j < 4 else READERS[j-3]
        _check(e["width"] == w and e["contrast"] == (k if j < 4 else k+"_interaction")
               and "simultaneous" in e, "incorrect effect order")
        x, native = detail[w, k]["query"], detail[w, "native"]["query"]
        if j < 4:
            compare(e, x)
        else:
            for d in _DOMAINS:
                close(e["domains"][d], x["domains"][d]-native["domains"][d])
    lead, other = q["effects"][8], q["effects"][11]
    win = _positive(lead) and lead["mean"] >= .01
    _check(q["checks"] == dict(useful_second_query=win, synergy=win and _positive(other)),
           "incorrect registration decision")


def reconcile(main, extra):
    check_guards(main, extra)
    more, q = extra["comparison"], main["intervention"]
    levels, detail = verify(more)
    main_checks(q, levels, detail)
    prev = profile()["profile"]
    fixed = {(x["model"], x["width"], x["reader"]): x for x in prev["levels"]}
    for (m, w, k), row in levels.items():
        if m != "single":
            compare(row, fixed["F1" if m == "F1" else "F2", w, k])
    for name in GROUPS:
        count = prev["effects"][0]["groups"][name]["targets"]
        _check(all(d["groups"][name]["targets"] == count for d in detail.values()),
               "changed repeat counts")
    for k, ref in (("primary", q), ("additional", more)):
        r = extra["independent"][k]
        _check(r["effects"] == 12 and 0 <= r["maximum"] < 3.e-13
               and isfinite(r["critical"]) and abs(r["critical"]-ref["critical"]) < 2.e-9,
               "failed independent intervals")
    return levels, detail


def entries():
    main = json.loads((PRIMARY / "result.json").read_bytes())
    extra = json.loads((HERE / "result.json").read_bytes())
    reconcile(main, extra)
    return main, extra
