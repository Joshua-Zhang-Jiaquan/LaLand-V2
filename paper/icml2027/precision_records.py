"""Read the four independent precision records without importing a model."""

from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
from statistics import median
import argparse

from operator_records import number, need

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT.parents[1] / "experiments/icml2027/wide_scan/evidence"
SOURCES = {
    "scalar.json": "579a1eda188d41e6a88190c5636039a45897e16285876e10b01c192e598da1a9",
    "stress.json": "cf05044d44cbde296c7db907fed795165edd8f9144ebe89e3adb053be5be2e3a",
    "timing-a.json": "62396280abb1af1178d2691eb7389f74d2b99a4d4f6e4bf8128a191f57202e08",
    "timing-b.json": "faadbe72e3936de88d7a37650f6a7852b0d29b4943bce7dcaa284bb621c285e0",
}
TEX = ROOT / "results/precision.tex"


def read(folder=EVIDENCE):
    data = {}
    for name, pin in SOURCES.items():
        raw = (folder / name).read_bytes()
        need(sha256(raw).hexdigest() == pin, "precision record changed")
        data[name] = json.loads(raw)
    return data


def timings(data):
    schedule = product((64, 256), (8, 64), (False, True), ("uniform", "recent", "repeated"))
    ratios = []
    for (pages, cut, gated, route), item in zip(schedule, data["cases"], strict=True):
        need(
            (pages, cut, gated, route) == tuple(item[k] for k in ("pages", "cut", "gated", "route"))
            and item["dim"] == 64
            and data["clock"] == "process_time_ns"
            and data["threads"] == 1,
            "timing case",
        )

        def measure(k):
            x = item["arms"][k]
            times = [a + b for a, b in x["pairs_ns"]]
            need(
                len(times) == 8
                and min(times) > 0
                and median(times) == x["median_ns"]
                and x["retained_bytes"] > 0
                and not x["nonpositive_when_present"]
                and not x["nonzero_when_empty"]
                and max(x["state_l2"], *x["gradient_l2"]) <= 3e-5,
                "timing parity",
            )
            return median(times), x["retained_bytes"]

        t, w = measure("pages")
        initial, b = measure("native")
        need(t > initial, "unexpected reversal on ordinary input")
        ratios.append((t / initial, w / b))
    return tuple(median(xs) for xs in zip(*ratios, strict=True))


def output(data):
    need(
        set(data) == set(SOURCES) and all(r["hardware_qualified"] is False for r in data.values()),
        "precision scope",
    )
    stress = data["stress.json"]
    pairs = [(r["case"], r["policy"], s) for r in stress["cases"] for s in r["seeds"]]
    need(
        stress["inputs"] == len(set(pairs)) == len(pairs) == 47
        and stress["candidate_final_reads"] == 4 * len(pairs)
        and stress["final_read_only"],
        "stress size",
    )
    err = {}
    for key in ("fp32_pages", "fp64_pages"):
        rows = [r[c][key] for r in stress["cases"] for c in ("pairs", "single")]
        need(
            all(
                x["nonpositive_features"] == x["nonpositive_queries"] == 0
                and 0 <= x["mass_max_rel"] < 5e-6
                and 0 <= x["mixed_max_abs"] < 1e-6
                and 0 <= x["kv_grad_l2"] < 5e-6
                for x in rows
            ),
            "changed stress outcome",
        )
        err[key] = number(max(x["state_grad_l2"]["k"] for x in rows))
    a, b = timings(data["timing-a.json"]), timings(data["timing-b.json"])
    need(math.isclose(a[1], b[1], rel_tol=0, abs_tol=0), "changed storage")
    scalar = data["scalar.json"]
    row = scalar["rows"][-1]
    need(
        row["pages"] == 32768
        and row["positions"] == 524288
        and scalar["dimension"] == 64
        and scalar["page_size"] == 16
        and scalar["ages"] == [1, 2],
        "scalar geometry",
    )
    x = row["methods"]["native"]
    need(
        0 < x["query_rel"] < 5e-6 < x["coordinate_rel"] and not x["nonpositive_features"],
        "changed scalar outcome",
    )
    s = (ROOT / "precision_template.tex").read_text()
    fields = dict(
        N=stress["inputs"],
        KEY=err["fp32_pages"],
        WIDE=err["fp64_pages"],
        SLOW=f"{a[0]:.3f} and {b[0]:.3f}",
        STORAGE=f"{a[1]:.2f}",
        FEATURE=number(x["coordinate_rel"]),
        QUERY=number(x["query_rel"]),
    )
    for key, value in fields.items():
        tag = "@" + key + "@"
        need(s.count(tag) == 1, "precision template")
        s = s.replace(tag, str(value))
    need("@" not in s, "missing measurement")
    return s


def verify():
    text = output(read())
    need(TEX.read_text() == text, "precision insert drift")
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--render", action="store_true")
    if parser.parse_args().render:
        TEX.write_text(output(read()))
    verify()
    print("Verified four precision records")
