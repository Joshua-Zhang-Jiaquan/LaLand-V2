"""Read only the published aggregates. No checkpoint or case loader."""

from hashlib import sha256
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "results/icml2027/screens"
PAIRED = "c0b200d264ef302eb4fe0ecbd498e6c467655c418eb33d6d13123449dfc1d30c"
CALIBRATION = "307e4f6efbe29cb4f3d78149724856107babc7924cf9eb9dc550f081a6ac43d6"
TRAINING = "7a65a9233dfe341d8f2cd19c18da933057c5e78898b1970b7b33b2d06f44d48b"
LEGACY = "02fe4077a4035a3cfca3db6495ab4b81b3e7866fc7880cc3b93e3b1696d62911"
SOURCES = {
    "native": (
        "9b3938a8237b28bcbbccfac3447f228f47fde2501233a1af3a8aab753375d4ca",
        "d474bdd5edcae54e62074b61b85610c421efa1327eb06fae419929776c74ce02",
    ),
    "protected": (
        "6e6d25cb936c2759882852a45b999dede8ec0950caae2137428c88d14800a1f1",
        "f87deb54a4398c9ce2a20a96911c90826fa5332bfd8252a33a96150a37f97aa8",
    ),
}
LANGUAGES = ("english", "chinese")
TASKS = ("span", "related", "math", "update")
LAYOUTS = ("original", "removed", "latest", "unrelated", "source_shift", "query_earlier")
CELLS = ("lexical_neural", "lexical_copy", "protected_neural", "protected_copy")
EFFECTS = {
    "route_neural": [-1, 0, 1, 0],
    "copy_lexical": [-1, 1, 0, 0],
    "copy_protected": [0, 0, -1, 1],
    "route_copy": [0, -1, 0, 1],
    "protected_copy_minus_lexical_neural": [-1, 0, 0, 1],
    "interaction": [1, -1, -1, 1],
}
SEED = 20261229
DRAWS = 10000


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path, digest):
    check(not path.is_symlink() and path.is_file(), "missing file")
    buf = path.read_bytes()
    check(sha256(buf).hexdigest() == digest, "measurement digest")
    return json.loads(buf)


def metadata(p):
    check(
        (p["protocol"], p["device"], p["split"], p["family"])
        == ("s17-single-read-dev-v2", "cpu", "development", "generation")
        and p["scheduled_training"] is False
        and p["exploratory"] is True,
        "scope",
    )
    check(
        p["cells"] == list(CELLS)
        and p["coefficients"] == EFFECTS
        and p["draws"] == DRAWS
        and p["bootstrap_seed"] == SEED,
        "contrast specification",
    )
    check(p["baseline"] == dict(queries=752, neural_scores_equal=True, receipt=LEGACY), "baseline")
    check(set(p["runs"]) == set(SOURCES), "missing comparison")
    for key, (source, pin) in SOURCES.items():
        check(
            p["runs"][key]["source_sha256"] == source and p["runs"][key]["receipt"] == pin,
            "route identity",
        )
        z = p["results"]["diagnostics"][key]
        check(
            z["queries"] == 752 and all(0 <= x <= 0.001 for x in z["maxima"].values()),
            "numerical tolerance",
        )
        for name, n in (("linked", 512), ("single", 240)):
            w = p["work"][key][name]
            check(
                w["prepared_blocks"] == w["index_queries"] == n
                and w["pointer_extra_lookups"] == 0
                and w["key_pages"] == w["value_pages"] == 3 * n
                and w["copy_id_pages"] == 2 * n,
                "retrieval budget",
            )


def match(a, b):
    check(
        math.isfinite(a) and math.isclose(a, b, rel_tol=0, abs_tol=1e-10), "numerical disagreement"
    )


def metric(q):
    check(set(q["cells"]) == set(CELLS) and set(q["contrasts"]) == set(EFFECTS), "columns")
    points = [q["cells"][k]["estimate"] for k in CELLS]
    for k, v in q["contrasts"].items():
        match(v["estimate"], sum(ci * pi for ci, pi in zip(EFFECTS[k], points, strict=True)))
    for x in (*q["cells"].values(), *q["contrasts"].values()):
        lo, hi = x["ci95"]
        check(math.isfinite(lo) and math.isfinite(hi) and lo <= hi, "invalid interval")
    return points


def counts(node):
    n = node["queries"]
    field = "net_exact" if "net_exact" in node["metrics"] else "exact"
    raw = metric(node["metrics"][field])
    for q in raw:
        check(-1 <= q <= 1 and (field == "net_exact" or q >= 0), "invalid rate")
        match(round(n * q), n * q)
    return [round(n * q) for q in raw]


def validate(p, cal, training):
    metadata(p)
    check(
        cal["paired_sha256"] == PAIRED
        and cal["training_sha256"] == TRAINING
        and training["split"] == "training"
        and cal["gate"] == training["gate"]
        and cal["family"] == "generation"
        and cal["eligible_for_nomination"] is False
        and cal["split"] == "development"
        and cal["exploratory"] is True
        and cal["seed"] == SEED
        and cal["draws"] == DRAWS,
        "training-only gate",
    )
    group = p["results"]["linked"]
    single = p["results"]["single"]
    check(
        set(group["tasks"]) == set(TASKS) and set(group["domains"]) == set(LANGUAGES),
        "linked coverage",
    )
    check(set(single) == {*LAYOUTS, "net", "net_by_language"}, "single coverage")
    total = counts(group["overall"])
    for subset in (group["tasks"], group["domains"]):
        check(
            [sum(col) for col in zip(*(counts(n) for n in subset.values()), strict=True)] == total,
            "exact groups",
        )
    check(
        [a - b for a, b in zip(counts(single["original"]), counts(single["removed"]), strict=True)]
        == counts(single["net"]),
        "net exact",
    )
    check(
        [
            sum(c)
            for c in zip(*(counts(single["net_by_language"][k]) for k in LANGUAGES), strict=True)
        ]
        == counts(single["net"]),
        "net languages",
    )
    for key, panel in (("tasks", group["tasks"]), ("conditions", {k: single[k] for k in LAYOUTS})):
        decisions = cal["results"][key]
        check(set(decisions) == set(panel), "gate coverage")
        for name, z in panel.items():
            a, b, c, d = counts(z)
            rec = decisions[name]
            check(
                rec["queries"] == z["queries"]
                and rec["accepted"] == 0
                and (rec["lexical"], rec["always"], rec["protected"], rec["calibrated"])
                == (a, d, c, c),
                "gate decisions",
            )
    return total, counts(single["net"])


TRANSITIONS = "2efb59e6e550356f766031cd45ae3c2627ba93147451cde2f7f78de966f90ac4"


def changes(groups, left, right):
    wins = losses = 0
    for cases in groups:
        for mask, n in cases.items():
            wins += n * int(mask[left] == "0" and mask[right] == "1")
            losses += n * int(mask[left] == "1" and mask[right] == "0")
    return wins, losses


def verify(p, cal, training, t):
    total, net = validate(p, cal, training)
    check(
        t["source"] == PAIRED
        and t["development_only"] is True
        and t["approvals"] is False
        and t["cells"] == [*CELLS, "separate_copy"]
        and t["checked_intervals"] == (8 * 3 + 6 * 3 + 3) * 11,
        "transition scope",
    )
    runs = t["correctness"]
    check(set(runs) == set(TASKS) | set(LAYOUTS), "task inventory")
    for name, group in runs.items():
        check(
            all(
                type(n) is int and n > 0 and len(mask) == 5 and set(mask) <= {"0", "1"}
                for mask, n in group.items()
            ),
            "invalid histogram",
        )
        check(all(mask[3] == mask[4] for mask in group), "separate/shared disagreement")
        target = (
            p["results"]["linked"]["tasks"][name] if name in TASKS else p["results"]["single"][name]
        )
        check(
            sum(group.values()) == target["queries"] == (128 if name in TASKS else 40), "group size"
        )
        check(
            [sum(v for k, v in group.items() if k[j] == "1") for j in range(4)] == counts(target),
            "transition margins",
        )
    linked = [runs[k] for k in TASKS]
    check(
        changes(linked, 0, 3) == (129, 1)
        and changes(linked, 1, 3) == (119, 0)
        and changes(linked, 0, 2) == (0, 25),
        "matched outcomes",
    )
    check(
        runs["span"].get("11011") == 25 and runs["related"].get("00011") == 119,
        "lost span and related outcomes",
    )
    check(changes([runs["original"]], 0, 1) == (36, 0) and net == [4, 40, 4, 40], "key baseline")
    check(total == [235, 244, 210, 363], "answer counts")
    original = p["historical"]
    check(
        original["sign"] == "protected shared minus separate augmented"
        and original["identical_pairs"] == dict(linked=348, single=185),
        "baseline definition",
    )
    z = p["results"]["linked"]["overall"]["metrics"]
    for m in z.values():
        metric(m)
    for name, ref in (("native", (0, 1)), ("protected", (2, 3))):
        diag = p["results"]["diagnostics"][name]["linked"]
        i, j = ref
        check(changes(linked, i, j) == (diag["wins"], diag["losses"]), "within-route gains")
        for idx, role in ((i, "native"), (j, "mixed")):
            check(diag[role]["exact"] == total[idx], "diagnostic agreement")
            match(diag[role]["answer_nll"], z["causal_nll"]["cells"][CELLS[idx]]["estimate"])
    return total, net


def load():
    return (
        read(ROOT / "shared-generation.json", PAIRED),
        read(ROOT / "copy-calibration-generation.json", CALIBRATION),
        read(ROOT / "copy-calibration-training.json", TRAINING),
        read(ROOT / "shared-transitions.json", TRANSITIONS),
    )


if __name__ == "__main__":
    print("linked and net single-key counts", verify(*load()))
