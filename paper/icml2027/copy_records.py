"""Rebuild the address-reader appendix from case-free, checksum-locked observations."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCES = {
    "screens/s17-lexical-s42.json": "47abf0adbe3e8f09c32605c2e57e11a2bc843d2150b3bb2882118d9495a31f85",
    "screens/selector-generation.json": "e9c26088413d1d805ac1702e94b582b6cd1fb62f484986b6647ba5e526744e08",
    "screens/selector-text.json": "f03789a778dae151bc02f3766841d1e794a78c8bf41e16068a32525010b49eea",
    "screens/copy-calibration-training.json": "7a65a9233dfe341d8f2cd19c18da933057c5e78898b1970b7b33b2d06f44d48b",
    "screens/copy-calibration-ordering.json": "2f6dd6b8087736c851d4647ec3a540a06b181c38c6be58301a55dacabb0b9f92",
    "screens/copy-support.json": "2089770bad143ea611afabc3f469d96c0d8f06749aaa5ffe658cbe3b699f54bc",
}
TASKS = {
    "span": "Direct span",
    "related": "Indirect",
    "update": "Latest revision",
    "math": "Arithmetic",
}
TEX = ROOT / "results/copy_detail.tex"


def check(status, why):
    if not status:
        raise ValueError(why)


def read(folder):
    rows = {}
    for key, value in SOURCES.items():
        raw = (folder / key).read_bytes()
        check(sha256(raw).hexdigest() == value, "checksum " + key)
        rows[Path(key).stem] = json.loads(raw)
    return rows


def columns(cell):
    t = cell["totals"]
    return [
        t["native"]["exact"],
        t["mixed"]["exact"],
        t["wins"],
        t["losses"],
        t["native"]["first"],
        t["mixed"]["first"],
    ]


def answer_rows(report):
    panel = report["linked"]
    check(
        report["draws"] == 10000
        and report["stratified"] is True
        and report["unit"] == "document"
        and panel["tasks"].keys() == TASKS.keys(),
        "linked strata",
    )
    body = []
    totals = []
    for k, name in TASKS.items():
        x = panel["tasks"][k]
        row = columns(x)
        check(
            x["totals"]["queries"] == 128
            and all(type(v) is int and 0 <= v <= 128 for v in row)
            and row[1] - row[0] == row[2] - row[3]
            and row[0] <= row[4]
            and row[1] <= row[5]
            and (row[1] - row[0]) / 128 == x["paired"]["exact"]["estimate"],
            "task outcome",
        )
        body.append(name + " & " + " & ".join(map(str, row)) + r"\\")
        totals.append(row)
    total = columns(panel["overall"])
    check(
        [sum(x) for x in zip(*totals, strict=True)] == total
        and panel["overall"]["totals"]["queries"] == 512
        and totals[-1][0] == totals[-1][1] == 0
        and totals[-1][4] > totals[-1][5],
        "linked total or arithmetic conclusion",
    )
    body.extend([r"\midrule", "All & " + " & ".join(map(str, total)) + r"\\"])
    v = panel["overall"]["paired"]["exact"]
    a, b = v["ci95"]
    check(a <= (total[1] - total[0]) / 512 == v["estimate"] <= b, "paired estimate")
    first = panel["first"]
    check(first["totals"]["queries"] == 32, "first query per document")
    before, after = columns(first)[:2]
    return dict(
        ANSWER_ROWS="\n".join(body),
        WINS=total[2],
        RELATED=totals[1][2],
        FIRST=f"{before}/32 and {after}/32",
        EXACT=f"+{100*v['estimate']:.2f} [{100*a:.2f}, {100*b:.2f}]",
    )


def language_rows(report):
    body = []
    delta = []
    for length in (4096, 16384):
        row = report[str(length)]
        domains = row["domains"]
        check(
            row["tokens"] == 65536 and set(domains) == {"chinese", "english", "math", "qa"},
            "text panel",
        )
        no = hit = 0.0
        for x in domains.values():
            value = x["no_support_penalty"] + x["supported_change"]
            check(
                x["tokens"] == 16384
                and x["touched"] == 2048
                and x["blocks"] == 512
                and math.isclose(value, x["nll_change"]["mean"], abs_tol=1e-12),
                "text accounting",
            )
            no += x["no_support_penalty"] / 4
            hit += x["supported_change"] / 4
        v = row["equal_domain"]
        a, b = v["interval95"]
        check(
            0 < a <= v["mean"] <= b
            and no > 0 > hit
            and math.isclose(no + hit, v["mean"], abs_tol=1e-12),
            "language conclusion",
        )
        delta.append(v["mean"])
        body.append(
            f"{length//1024}K & {no:+.6f} & {hit:+.6f} & {v['mean']:+.6f} & [{a:+.6f}, {b:+.6f}]"
            + r"\\"
        )
    contrast = report["additional_change_16k_minus_4k"]
    check(
        math.isclose(contrast["mean"], delta[1] - delta[0], abs_tol=1e-12)
        and contrast["interval95"][0] < 0 < contrast["interval95"][1],
        "difference across lengths",
    )
    return dict(TEXT_ROWS="\n".join(body))


def abstention(base, order, support):
    labels = base["linked"]
    n = sum(x["correct"] for x in labels.values())
    check(
        base["split"] == order["split"] == support["split"] == "training"
        and support["gate"] == base["gate"]
        and support["ordering"] == SOURCES["screens/copy-calibration-ordering.json"]
        and support["training"]
        == order["training"]
        == SOURCES["screens/copy-calibration-training.json"]
        and support["reference"] == order["reference"]
        and support["eligible_for_nomination"] is False,
        "different training protocols",
    )
    check(
        set(labels) == set(TASKS)
        and sum(x["requests"] for x in labels.values()) == 16384
        and order["separate"]["proposals"] == n
        and sum(x["accepted"] for x in labels.values()) == 0
        and base["calibration"]["active_documents"] == 2
        and order["positive_third"] is True,
        "invalid activation statement",
    )
    m = support["calibration_maxima"]
    high = m["conflict"]
    d = high["documents"]
    check(
        m["identical_conflict_sets"] is True
        and d == high["blocks"]
        and d >= 3
        and all(
            order[k]["documents_strictly_higher"] == d and order[k]["documents_tied"] == 0
            for k in ("fit", "separate")
        )
        and high["total"]["slots"] == 4 * d
        and sum(x["unsupported_harm"] for x in high["by_slot"]) == high["total"]["unsupported_harm"]
        and high["four_correct"] <= high["support"]["full"],
        "invalid conflict accounting",
    )
    for role, key in (("calibration", "calibration"), ("separate", "natural")):
        q = support["actual_activations"][role]["all_activated"]
        check(
            q["documents"] == base[key]["active_documents"]
            and q["blocks"] == sum(x["active_blocks"] for x in base[key]["by_length"].values())
            and base[key]["documents"] == order["documents"] == 3072,
            "changed activations",
        )
    return dict(
        CAL_ROWS=f"{order['documents']:,}",
        CORRECT=f"{n:,}",
        PLAIN_ON=base["natural"]["active_documents"],
        CONFLICT=d,
        FOUR=high["four_correct"],
        MISSING=high["total"]["unsupported_harm"],
        SLOTS=high["total"]["slots"],
    )


def build(items):
    a = items["selector-generation"]
    b = items["selector-text"]
    left, right = a["source"], b["source"]
    check(
        all(
            left[k] == right[k]
            for k in ("selector", "native", "mixture", "data", "device", "beta", "split")
        )
        and left["split"] == "development"
        and left["device"] == "CPU"
        and left["native"]["precision"] == "bf16"
        and left["native"]["checkpoint"] == items["s17-lexical-s42"]["checkpoint"]
        and left["beta"] == 0.5
        and right["draws"] == 10000
        and right["slots"] == 4,
        "unmatched neural conditions",
    )
    text = (ROOT / "copy_template.tex").read_text()
    values = {
        **answer_rows(a["results"]),
        **language_rows(b["results"]),
        **abstention(
            items["copy-calibration-training"],
            items["copy-calibration-ordering"],
            items["copy-support"],
        ),
    }
    for name, v in values.items():
        key = "@@" + name + "@@"
        check(key in text, "missing substitution " + name)
        text = text.replace(key, str(v))
    check("@@" not in text, "unresolved placeholder")
    return text


def verify(source):
    text = build(read(source))
    check(TEX.read_text() == text, "copy results drift")
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    source = ROOT.parents[1] / "results/icml2027"
    if args.render:
        TEX.write_text(build(read(source)))
    verify(source)
    print("Verified six records and two copy tables")
