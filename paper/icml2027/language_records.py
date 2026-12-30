"""Recover the ordinary-language comparison and rare-trigger check from public records."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

from shared_records import need, close, points

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parents[1]
TEX = ROOT / "results/language.tex"
TEXT = "results/icml2027/screens/shared-text.json"
EARLY = "results/icml2027/screens/copy-calibration-text.json"
SIGNATURE = "experiments/icml2027/signature_dev/text.json"
RISK = "experiments/icml2027/activation_risk/sensitivity.json"
SOURCES = {
    TEXT: "d9b07037862e7c6b33dcd5b1bb736e517ecfde2d0a2459623318645ad26cd8f0",
    EARLY: "078c7bd27569c42cbf065645c87f15d2411a3be6cc8b2fa9564de9386f139d46",
    SIGNATURE: "63e1ea9dd9edd7d869d58c792439a2e400cbb1eea16cb98bb8381b55f4f66abe",
    RISK: "9f225d75fb5161cdf55a7f6566a7c5f51ba20702774eb08a3a685a70b1c13061",
}
LENGTHS = ("4096", "16384")
LABELS = ("Lexical", "Lexical + IDs", "Protected", "Protected + IDs", "Protected + lookup")


def read(root=BASE):
    data = {}
    for k, h in SOURCES.items():
        b = (root / k).read_bytes()
        need(sha256(b).hexdigest() == h, "changed language record")
        data[k] = json.loads(b)
    return data


def identification(row, key):
    x = row["effects"][key]["overall"]
    need(x["upper"] == x["lower"], "unidentified score")
    return x["upper"]["mean"]


def sample(data):
    shared, affine, other, risk = [data[k] for k in (TEXT, EARLY, SIGNATURE, RISK)]
    need(
        shared["split"] == affine["split"] == other["source"]["split"] == "development"
        and shared["family"] == affine["family"] == other["source"]["family"] == "text"
        and shared["bootstrap_seed"] == other["source"]["seed"] == 20261229
        and shared["draws"] == other["source"]["draws"] == 10000
        and other["source"]["paired_sha256"] == affine["paired_sha256"] == SOURCES[TEXT]
        and risk["inputs"]
        == dict(
            earlier_affine=SOURCES[EARLY], paired=SOURCES[TEXT], paired_rules=SOURCES[SIGNATURE]
        ),
        "different parents",
    )
    scores = []
    for n, expected in zip(LENGTHS, (1, 0), strict=True):
        row = shared["results"][n]
        native, active, idle = [points(row[k]) for k in ("full", "active", "inactive")]
        need(row["documents"] == 256 and row["tokens"] == 65536, "wrong text size")
        for i in range(4):
            close(native[i], (active[i] + 7 * idle[i]) / 8)
            close(idle[i], idle[i // 2 * 2])
        coverage = other["results"]["coverage"][n]
        a = other["results"]["effects"]
        for arm in (affine["results"], a["affine"]):
            doc = arm["lengths"][n]
            need(doc["active_blocks"] == 0 and doc["blocks"] == 2048, "changed affine decision")
            close(identification(doc, "full_nll"), native[2])
        obs = a["lookup"]["lengths"][n]
        need(
            coverage["lookup"]["accepted"] == obs["active_blocks"] == expected
            and obs["affected_documents"] == expected
            and obs["blocks"] == 2048
            and obs["wrong_top"] == obs["touched"] == 4 * expected
            and obs["supported"] == obs["correct_top"] == 0,
            "different lookup decision",
        )
        mixed = identification(obs, "full_nll")
        for k, base in (("minus_protected", 2), ("minus_lexical", 0), ("minus_always", 3)):
            close(identification(obs, k), mixed - native[base])
        close(mixed - native[2], obs["miss_penalty"])
        close(obs["miss_penalty"], obs["ceiling"])
        cap = 4 * expected * math.log(2) / 65536
        need(
            (not expected and obs["miss_penalty"] == 0)
            or (expected and 0 < obs["miss_penalty"] < cap),
            "miss cost or abstention changed",
        )
        scores.append(native + [mixed])
    return scores


def bound(data):
    record = data[RISK]
    maximum = math.log(2) / 8
    close(record["maximum_per_document_nats_per_token"], maximum)
    x = record["results"]["lookup"]
    need(
        record["independent_documents_assumed"] is True
        and record["comparator"] == "protected_neural"
        and record["joint_confidence"] == 0.95
        and x["documents"] == 256
        and (x["affected_4k"], x["affected_16k"], x["union_count_upper"]) == (1, 0, 1),
        "different sensitivity target",
    )
    estimates = []
    for name, family in (("individual", 1), ("simultaneous", 3)):
        s = x[name]
        p = 1 / 256
        q = s["event_rate_upper"]
        need(s["rules"] == family and p < q < 1, "event probability")
        div = p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))
        need(abs(256 * div - math.log(20 * family)) < 1e-8, "inconsistent sensitivity equation")
        close(s["added_nats_per_token_upper"], q * maximum)
        estimates.append(s["added_nats_per_token_upper"])
    return estimates


def output(data):
    short, full = sample(data)
    one, three = bound(data)
    panel = data[TEXT]["results"]

    def contrast(k):
        v = panel["16384"]["full"]["contrasts"][k]
        lo, hi = v["ci95"]
        need(0 < lo <= v["estimate"] <= hi, "unverified 16K increase")
        return f"{v['estimate']:.5f} [{lo:.5f}, {hi:.5f}]"

    fields = dict(
        ROWS="\n".join(
            f"{label} & {x:.6f} & {y:.6f} & {x-short[0]:+.6f} & {y-full[0]:+.6f} " + r"\\"
            for label, x, y in zip(LABELS, short, full, strict=True)
        ),
        ROUTE=contrast("route_neural"),
        COPY=contrast("copy_protected"),
        IDLE=f"{panel['16384']['inactive']['contrasts']['route_neural']['estimate']:.5f}",
        LOOKUP=f"{short[-1]-short[2]:.7f}",
        ONE=f"{one:.6f}",
        THREE=f"{three:.6f}",
    )
    need(
        full[-1] == full[2] and full[-1] > full[0] and short[-1] > short[0], "unexpected comparison"
    )
    doc = (ROOT / "language_template.tex").read_text()
    for k, v in fields.items():
        marker = "@" + k + "@"
        need(doc.count(marker) == 1, "changed table template")
        doc = doc.replace(marker, v)
    need("@" not in doc, "missing text estimate")
    return doc


def verify():
    doc = output(read())
    need(doc == TEX.read_text(), "language insert drift")
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--render", action="store_true")
    if parser.parse_args().render:
        TEX.write_text(output(read()))
    verify()
    print("Verified the four ordinary-language and sensitivity records")
