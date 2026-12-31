"""Reconcile the four published comparisons on their own units and populations."""

from pathlib import Path
import json
import math

from boundary_snapshot.report import report
from donor_65.members import sha, read, require

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("F1", "F2", "H1", "H2")
WINDOW = "882a984de2fc6696a8843069dd297de698118502b0f54d4d7fc57c9193798982"
PROGRESS = "6594c4c1063b1cddfbe7ea1761c44e30334c64dfefb4f24edf30483543cc5581"
GAPS = "cf328d3dcac04e01068e0106b0ce5d236ad5fce3170092a1313cb0b7b62f40f1"
CASES = "0ba7384a55db25492083cab59fee4d602cb1850cde54abe528c53f8491a6500e"


def eq(x, y):
    require(
        math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-12), "inconsistent sign or value"
    )


def load():
    w = read(ROOT / "window_gain/evidence/windows-10882.json", WINDOW)
    t = read(ROOT / "retained_context/evidence/step-10882.json", PROGRESS)
    g = read(ROOT / "shared_stages/evidence/all-10882.json", GAPS)
    old = json.loads((ROOT / "shared_stages/evidence/f2-10882.json").read_bytes())
    require(
        {k: v for k, v in g.items() if k not in ("readers", "differences")}
        == {k: v for k, v in old.items() if k not in ("readers", "differences")}
        and g["readers"]["F2"] == old["readers"]["F2"],
        "earlier F2 result changed",
    )
    for step, pin in t["inputs"].items():
        pattern = "windows" if int(step) in (8954, 10882) else "ordinary"
        require(
            sha(ROOT / f"window_gain/evidence/{pattern}-{step}.json") == pin,
            "changed language input",
        )
    verify(w, t, g, report())
    return w, t, g


def verify(w, t, g, bounds):
    require(
        w["step"] == g["step"] == 10882
        and w["cap"] == t["training"] == 65536
        and w["positions"] == 6778774528
        and t["additional_positions"] == 2**31
        and t["steps"] == [8834, 8954, *range(9088, 10881, 128), 10882]
        and set(t["inputs"]) == set(map(str, t["steps"][1:]))
        and t["inputs"]["10882"] == WINDOW,
        "wrong training exposure",
    )
    v = w["results"]
    require(
        w["seed"] == g["seed"] == v["seed"] == t["results"]["seed"] == 42
        and g["draws"] == t["results"]["draws"] == v["draws"] == 10000
        and w["split"] == g["split"] == t["split"] == "development"
        and tuple(w["readers"]) == tuple(g["readers"]) == ARMS,
        "wrong analysis scope",
    )
    require(
        t["order"] == v["ordinary"]["cases"] == CASES
        and t["long"] == v["ordinary"]["cap"] == 16384
        and t["short"] == 4096
        and t["documents"] == 256
        and t["targets"] == 65536
        and v["constructed"]["cap"] == 65536
        and v["constructed"]["documents"] == 40
        and (g["documents"], g["targets"], g["bytes"]) == (16, 4096, 15312)
        and g["units"] == "bits per UTF-8 target byte",
        "panels mixed",
    )
    raw = t["results"]["metric"]["nll"]["all"]
    ordinary = v["ordinary"]["metrics"]["nll"]
    for a in ARMS:
        p = ROOT / "boundary_snapshot/evidence" / f"{a}-10882.json"
        b = bounds[a, 10882]
        gate = json.loads(
            (ROOT / "gate_margins/evidence" / f"{a}-10882.json").read_bytes()
        )
        win = w["readers"][a]
        reader = g["readers"][a]
        h = reader["header"]
        identity = h["identity"]
        require(
            h["boundary"] == sha(p)
            and h["precision"] == "cpu-bf16"
            and h["seed"] == 42
            and h["split"] == "development"
            and identity["arm"] == a
            and identity["step"] == 10882
            and identity["cycle"] == 4
            and identity["positions"] == w["positions"]
            and identity["seed"] == 42
            and identity["checkpoint"] == win["checkpoint"] == b["checkpoint"]
            and t["gates"][a] == gate["chain"]
            and gate["passed"] is True
            and b["reported_gate"] is True
            and win["reported_gate"] is True
            and not win["blocked"],
            "unlinked reader",
        )
        eq(ordinary[a + "_full"]["mean"], b["development_nll"])
        for panel in (v["ordinary"], v["constructed"]):
            c = panel["metrics"]["nll"]
            eq(c[a + "_4k"]["mean"] - c[a + "_full"]["mean"], c[a + "_gain"]["mean"])
        counts = v["injected"]["arms"][a]
        require(
            counts["all"]["n"] == 40
            and all(
                counts["all"][k] == counts["english"][k] + counts["chinese"][k]
                for k in (
                    "exact",
                    "removed",
                    "latest",
                    "stale",
                    "unrelated",
                    "net",
                    "hit",
                    "n",
                )
            ),
            "invalid paired counts",
        )
        d = raw[a]
        for k, field in (("_4k", "short"), ("_full", "long"), ("_gain", "context")):
            eq(ordinary[a + k]["mean"], d["final_" + field]["mean"])
        eq(
            d["progress_long"]["mean"] - d["progress_short"]["mean"],
            d["change"]["mean"],
        )
        eq(
            d["final_context"]["mean"] - d["initial_context"]["mean"],
            d["change"]["mean"],
        )
        for setting in ("base", "fixed", "posterior", "static"):
            eq(
                reader["native"][setting]["mean"] - g["qwen"][setting]["mean"],
                reader["gap"][setting]["mean"],
            )
    for k, d in g["differences"].items():
        l, r = k.split("_minus_")
        for n, cell in d["native"].items():
            eq(
                g["readers"][l]["native"][n]["mean"]
                - g["readers"][r]["native"][n]["mean"],
                cell["mean"],
            )
    f = raw["F2"]
    primary = all(f[x]["ci95"][0] > 0 for x in ("change", "final_context"))
    require(
        t["results"]["f2_positive_level_and_change"] is primary,
        "inconsistent level criterion",
    )
    for a, b in (("F2", "F1"), ("H2", "H1")):
        eq(
            raw[a + "_vs_" + b]["change"]["mean"],
            raw[a]["change"]["mean"] - raw[b]["change"]["mean"],
        )
