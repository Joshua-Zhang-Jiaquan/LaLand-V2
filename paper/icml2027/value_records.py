"""Read case-free measurements. Keep generated diagnostics distinct from S17."""

from hashlib import sha256
from itertools import permutations, product
from pathlib import Path
from statistics import median

import argparse
import json
import math
import re

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT.parents[1] / "experiments/icml2027"
TEX = ROOT / "results/value_detail.tex"
SOURCES = {
    "value_check/evidence/stress.json": "b938feed2b841a8c3e8d8e23db52cdad8ae7fe5d049cd12b51e20f72df5b702e",
    "value_check/evidence/timing-a.json": "22b99de60cc319d4e60200c6ae9c180c8373c4645cf9c1cfa297f7a3a4e786f7",
    "value_check/evidence/timing-b.json": "7f26b3eac36e692366f234ef7d4f39256163756c933ec224769f73e3e47f9b22",
    "value_sample/evidence.json": "d7d80d1748dc4d11cd94add84683a28c8569dd1d845d39516d7768eca2bf6613",
}
DESIGN = "788c8d5445b0dff80807afac0953dc10c9cf64baa994fa76ccd41f1afe7a030c"
GUARD = "bf4698d8dbf61fa1c422bbfc73a6bf55a53612a3b9bf4584535daa1392fcc13e"
CHECKPOINT = "769601fffb49208a3fa4a42daceaa5499c9aa0ab5702a7f804d745e5827f8572"


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(root=INPUTS):
    result = {}
    for path, pin in SOURCES.items():
        data = (root / path).read_bytes()
        need(sha256(data).hexdigest() == pin, "changed evidence " + path)
        result[path] = json.loads(data)
    return result


def panel(stress):
    need(
        stress["generated"] is True
        and stress["approved"] is False
        and stress["device"] == "cpu"
        and stress["design"] == GUARD,
        "stress design",
    )
    modes = ("removed", "opposed", "retained")
    cuts = ((8,), (2, 6), (4, 4), (2, 2, 2, 2))
    tags = product(modes, (0, 8, 12, 16, 20, 22, 24, 26, 30), (-1, 1), cuts)
    counts = dict(
        ARTIFICIAL=0,
        FAULTS=0,
        REPAIRED=0,
        ALREADY=0,
        RETAINED=0,
        CAUGHT=0,
        POSITIVE=0,
        RETAINED_CASES=0,
    )
    for spec, item in zip(tags, stress["examples"], strict=True):
        kind, e, sign, sections = spec
        need(
            (item["kind"], item["exponent"], item["sign"], tuple(item["cuts"])) == spec
            and item["target"] == (8 if kind == "retained" else 24)
            and item["denominator"] == 24
            and len(item["flags"]) == 3
            and not item["flags"][0],
            "fixture identity",
        )
        obs = item["values"]
        flag = any(item["flags"])
        need(
            all(math.isfinite(v) for v in obs.values())
            and obs["guard"] == obs["positive" if flag else "mass"],
            "guarded arithmetic",
        )
        counts["ARTIFICIAL"] += 1
        wrong = {k: v != item["target"] for k, v in obs.items()}
        if kind == "retained":
            counts["RETAINED_CASES"] += 1
            counts["RETAINED"] += wrong["mass"]
            counts["CAUGHT"] += flag
            counts["POSITIVE"] += wrong["positive"]
        else:
            counts["FAULTS"] += wrong["mass"]
            counts["REPAIRED"] += wrong["mass"] and not wrong["guard"]
            counts["ALREADY"] += flag and not wrong["mass"]
    return counts


def timing(run):
    need(
        run["device"] == "cpu"
        and run["design"] == GUARD
        and run["clock"] == "CPU process time"
        and run["threads"] == 1
        and run["synthetic"] is True
        and run["hardware_qualified"] is False
        and run["orders"] == list(map(list, permutations(("adaptive", "guarded", "batch")))),
        "timing policy",
    )
    ratios = []
    cases = product((64, 256), (8, 64), (False, True), ("uniform", "recent", "repeated"))
    ordinary = [r for r in run["cases"] if r["route"] not in ("frequent", "delayed")]
    for tag, row in zip(cases, ordinary, strict=True):
        need(
            tuple(row[k] for k in ("pages", "cut", "gated", "route")) == tag
            and row["work"]["guarded"] == row["work"]["adaptive"],
            "unmatched read work",
        )
        times = []
        for mode in ("adaptive", "guarded"):
            m = row["checks"][mode]["ms"]
            need(
                len(m) == 6 and all(t > 0 and math.isclose(f + b, t) for f, b, t in m),
                "nonpaired update",
            )
            times.append(median(t for f, b, t in m))
        ratios.append(times[1] / times[0])
    return f"{100*(median(ratios)-1):.1f}"


def scientific(x):
    need(math.isfinite(x) and x > 0, "invalid statistic")
    m, e = f"{x:.2e}".split("e")
    return rf"\({m}\times 10^{{{int(e)}}}\)"


def trained(report):
    src = report["source"]
    need(
        src["design"] == DESIGN
        and src["checkpoint"] == CHECKPOINT
        and src["device"] == "cpu"
        and src["precision"] == "bf16"
        and src["training"] is False
        and src["split"] == "development"
        and src["exploratory"] is True
        and report["documents"] == 8,
        "application",
    )
    rows = []
    stats = {
        "ALL": 0,
        "NONEMPTY": 0,
        "ALARMS": 0,
        "MISSED": 0,
        "OVER": 0,
        "NONPOS": 0,
        "SWITCH": 0,
        "DISAGREE": 0,
        "STAGE": 0,
        "OTHERS": 0,
        "REPEATED": 0,
    }
    maxima = []
    for n in (4096, 16384):
        view = report["results"][str(n)]
        routes = view["routes"]
        need(
            routes["suffix_queries"] == 64 and 0 <= routes["companion_changes"] <= 64,
            "selected pair counts",
        )
        stats["REPEATED"] += routes["suffix_queries"]
        stats["SWITCH"] += routes["companion_changes"]
        stats["DISAGREE"] += routes["lexical_disagreements"]
        stats["OTHERS"] += routes["first_page_changes"]
        for key, name in (
            ("packed", "Full lexical"),
            ("native", "Suffix lexical"),
            ("protected", "Suffix protected"),
        ):
            bank = view["banks"][key]
            c, e = bank["counts"], bank["errors"]
            need(
                c["queries"] == (n // 4 if key == "packed" else 64)
                and c["empty"] == (16 if key == "packed" else 0),
                "read inventory",
            )
            kept = c["queries"] - c["empty"]
            for field in ("mass_relative", "numerator_per_mass", "normalized_value", "state_l2"):
                z = e[field]
                need(
                    z["n"] == kept - (c["nonpositive"] if field == "normalized_value" else 0)
                    and 0 <= z["median"] <= z["p99"] <= z["maximum"],
                    "error metric",
                )
            need(
                (c["exceed"] > 0) == (e["normalized_value"]["maximum"] > 1e-4)
                and 0 <= c["miss"] <= c["exceed"],
                "threshold comparison",
            )
            need(
                c["union"] == c["mass_alarm"]
                and not c["prior_alarm"]
                and not c["selected_alarm"]
                and (key == "packed" or c["union"] == 0),
                "alarm source",
            )
            if key == "packed":
                stats["ALL"] += c["queries"]
                stats["NONEMPTY"] += kept
            for k, f in (
                ("ALARMS", "union"),
                ("MISSED", "miss"),
                ("OVER", "exceed"),
                ("NONPOS", "nonpositive"),
                ("STAGE", "stage_alarm"),
            ):
                stats[k] += c[f]
            maxima.append(bank["peak_abs_value"])
            cols = [name, str(n // 1024) + "K", f"{kept:,}"]
            cols.extend(
                scientific(e[k]["maximum"])
                for k in ("mass_relative", "numerator_per_mass", "normalized_value", "state_l2")
            )
            rows.append(" & ".join(cols) + r"\\")
    need(
        all(stats.pop(k) == 0 for k in ("DISAGREE", "OTHERS", "STAGE", "NONPOS", "MISSED")),
        "unexpected routing or numerical failures",
    )
    return dict(**stats, PEAK=f"{max(maxima):.3g}", VALUE_TABLE="\n".join(rows))


def build(records):
    stress, a, b, data = (records[k] for k in SOURCES)
    need(a != b, "duplicate timing")
    values = dict(**panel(stress), **trained(data), COST_A=timing(a), COST_B=timing(b))
    source = (ROOT / "value_template.tex").read_text()
    need(set(re.findall("@([A-Z_]+)@", source)) == set(values), "wrong numerical template")
    for name, x in values.items():
        source = source.replace("@" + name + "@", f"{x:,}" if type(x) is int else str(x))
    need("@" not in source, "undefined field")
    return source


def verify():
    text = build(read())
    need(text == TEX.read_text(), "numerical study drift")
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--render", action="store_true")
    if parser.parse_args().render:
        TEX.write_text(build(read()))
    verify()
    print("Verified signed stress measurements and six S17 samples")
