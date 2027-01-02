"""Check the two fixed-weight query reports using only their published aggregates."""

from hashlib import sha256
import json
import math

from cycle_four_records import BASE, ROOT, need

TEX = ROOT / "results/query_intervention.tex"
TEMPLATE = ROOT / "query_intervention_template.tex"
PRIMARY = "refinement_trial/result.json"
PROFILE = "query_profile/result.json"
SOURCES = {
    PRIMARY: "c67c61cbeb70363a036962a39bb097804b17473c7d4a9e50e3541e7f2659814e",
    PROFILE: "405a50e83698bca687b7bbe5b5c99106ad69ebef5113d798b714c9260f0dbd46",
}
SHARED = set()
READERS = {"native": "Native", "calibrated": "Calibrated", "contextual": "Contextual",
           "context_alternative": "Separate fit"}
WIDTHS = (4, 16)
DOMAINS = ("English", "Chinese", "math", "QA")
GROUPS = {"boundary": 24, "far": 946, "inside": 14174, "unseen": 1240}
N = 64 * 256


def load():
    out = {}
    for path, pin in SOURCES.items():
        data = (BASE / path).read_bytes()
        need(sha256(data).hexdigest() == pin)
        out[path] = json.loads(data)
    return out


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return sha256(raw).hexdigest()


def close(x, y):
    need(type(x) in (float, int) and math.isfinite(x) and abs(x - y) <= 2e-12)


def count(x, maximum=N):
    need(type(x) is int and 0 <= x <= maximum)
    return x


def index(rows, *keys):
    out = {tuple(r.get(k) for k in keys): r for r in rows}
    need(len(rows) == len(out))
    return out


def binding(r, p):
    need((r["seed"], r["model_step"], r["positions"], r["split"]) ==
         (42, 11778, 10_000_000_000, "development"))
    need(r["linked_targets"] == p["linked_targets"] ==
         "b3f2dfcceaaa136553b8755f9e5b7d0d74e98ad469f3908dede69779f44db772")
    need(r["panel_digest"] == p["panel_digest"] ==
         "f437ea474c7c73c4ac3ee4ff7ea3d2e1ca56430ec136b69ebcb469181ee38501")
    need(r["pins"]["refinement_trial/DESIGN.md"] ==
         "5b1511039a96a741f35a3d6a7d97e5d2f28aa3fd97b9e6dc91b101c77a4aa868")
    need(p["pins"]["query_profile/DESIGN.md"] ==
         "edb45304a9403eff16679e68e0645acda8d0875647c8179f4d1effa3c20ab4d8")
    receipts = p["input_receipts"]
    need(set(receipts) == {f"{a}-{w}" for a in ("F1", "F2", "F2single") for w in WIDTHS}
         and digest(receipts) == "b33eeca34f07defae2451c95032c7c69c67c4d75805e24fd5d3586aca6ad36a0"
         and {k: x for k, x in receipts.items() if k.startswith("F2")} == r["receipt_hashes"])
    guard = p["guards"]
    need(guard["mutated"] == guard["windows"] == 2 * 64
         and guard["script"] == "323feaece8fa0faf5388d1c9474c6f5a593bf57e2a5774acb704a74cf0d412b8"
         and guard["switch"] == p["pins"]["refinement_trial/switch.py"])
    need([g["width"] for g in guard["widths"]] == list(WIDTHS))
    for rec in guard["widths"]:
        width = rec["width"]
        calls = width + 2
        for path, mode in (("identity", "intact"), ("single", "single"), ("alternate", "disabled")):
            need(rec[path] == dict(mode=mode, calls=calls, blocks=width * 32 + 8,
                                   query_calls=calls * (2 if mode == "intact" else 1)))


def family(block, audit):
    """Recover joint limits from the reported bootstrap SDs and family critical value."""
    need((block["documents"], block["targets"], block["draws"], block["seed"]) ==
         (64, N, 20000, 177313))
    need(not block["interactions"] and len(block["effects"]) == audit["effects"] == 12
         and 0 <= audit["maximum"] < 1e-12 and block["critical"] > 0)
    close(audit["critical"], block["critical"])
    for row in block["effects"]:
        need(row["descriptive"] is False and row["sd"] > 0)
        half = block["critical"] * row["sd"]
        lo, hi = row["simultaneous"]
        left, right = row["pointwise"]
        close(lo, row["mean"] - half)
        close(hi, row["mean"] + half)
        need(lo <= left <= row["mean"] <= right <= hi)


def vector(row):
    need(set(row["domains"]) == set(DOMAINS))
    values = [row["domains"][k] for k in DOMAINS]
    close(row["mean"], math.fsum(values) / len(values))
    return values


def difference(row, before, after):
    for value, a, b in zip(vector(row), vector(before), vector(after)):
        close(value, a - b)
    close(row["mean"], before["mean"] - after["mean"])


def changes(row, before, after):
    difference(row, before, after)
    need(sum(count(row[k], 64) for k in ("wins", "ties", "losses")) == 64)
    fixed, broken = count(row["fixed"]), count(row["broken"])
    common = after["correct"] - fixed
    need(common == before["correct"] - broken and 0 <= common <= N - fixed - broken)
    return fixed - broken


def check_groups(diag):
    groups = diag["groups"]
    need(set(groups) == set(GROUPS))
    for name, size in GROUPS.items():
        row = groups[name]
        need(row["targets"] == size and count(row["fixed"]) + count(row["broken"]) <= size)
        close(row["contribution"], size * row["mean"] / N)
    for k in ("fixed", "broken"):
        need(sum(row[k] for row in groups.values()) == diag["query"][k])
    close(math.fsum(row["contribution"] for row in groups.values()), diag["query"]["mean"])


def validate(d):
    r, p = d[PRIMARY], d[PROFILE]
    binding(r, p)
    main, extra = r["intervention"], p["comparison"]
    family(main, p["independent"]["primary"])
    family(extra, p["independent"]["additional"])
    effects = index(main["effects"], "width", "contrast")
    additional = index(extra["effects"], "width", "kind", "reader")
    original = index(main["losses"], "width", "reader", "mode")
    levels = index(extra["losses"], "width", "reader", "arm")
    details = index(extra["diagnostics"], "width", "reader")
    views = {(w, k) for w in WIDTHS for k in READERS} | {(16, "lookup4")}
    need(set(details) == views)
    need(set(original) == {(*v, arm) for v in views for arm in ("single", "intact")})
    need(set(levels) == set(original) | {(*v, "F1") for v in views})
    need(set(effects) == {(w, k) for w in WIDTHS for k in
                          (*READERS, "calibrated_interaction", "contextual_interaction")})
    need(set(additional) == {(w, "equal", k) for w in WIDTHS for k in READERS}
         | {(None, "additional", k) for k in READERS})
    for key, row in levels.items():
        count(row["correct"])
        need(min(vector(row)) >= 0)
        if key in original:
            need(all(row[field] == original[key][field] for field in ("mean", "domains", "correct")))
    for (width, name), diag in details.items():
        first, single, intact = (levels[width, name, k] for k in ("F1", "single", "intact"))
        equal = changes(diag["equal"], first, single)
        query = changes(diag["query"], single, intact)
        need(changes(diag["total"], first, intact) == equal + query)
        close(diag["total"]["mean"], diag["query"]["mean"] + diag["equal"]["mean"])
        check_groups(diag)
        if name in READERS:
            difference(effects[width, name], single, intact)
            difference(additional[width, "equal", name], first, single)
    for w in WIDTHS:
        for k in ("contextual", "calibrated"):
            difference(effects[w, k + "_interaction"], effects[w, k], effects[w, "native"])
    for k in READERS:
        difference(additional[None, "additional", k], effects[16, k], effects[4, k])
    contextual = effects[16, "contextual"]
    interaction = effects[16, "contextual_interaction"]
    useful = contextual["mean"] >= .01 and contextual["simultaneous"][0] > 0
    synergy = useful and interaction["simultaneous"][0] > 0
    need(main["checks"]["useful_second_query"] is useful and main["checks"]["synergy"] is synergy)
    need(not useful and not synergy and interaction["simultaneous"][0] <= 0)
    need(all(row["simultaneous"][0] <= 0 <= row["simultaneous"][1]
             for row in (*effects.values(), *additional.values())))
    need(digest(main) == p["primary_digest"])
    return effects, additional, details[16, "contextual"]["query"]


def cell(row):
    lo, hi = row["simultaneous"]
    return rf"\({1000 * row['mean']:+.3f}\,[{lo * 1000:+.3f},{hi * 1000:+.3f}]\)"


def render(d):
    effects, extra, query = validate(d)
    rows = []
    for k, label in READERS.items():
        cells = (effects[4, k], effects[16, k], extra[16, "equal", k])
        rows.append(" & ".join([label, *map(cell, cells)]) + r" \\")
    cross = effects[16, "contextual_interaction"]
    lo, hi = cross["simultaneous"]
    values = {
        "ROWS": "\n".join(rows),
        "INTERACTION": rf"\({cross['mean']:+.7f}\)",
        "BAND": rf"\([{lo:+.7f},{hi:+.7f}]\)",
        "FIXED": str(query["fixed"]), "BROKEN": str(query["broken"]),
        "NET": str(query["broken"] - query["fixed"]),
    }
    text = TEMPLATE.read_text()
    for name, value in values.items():
        tag = "@" + name + "@"
        need(text.count(tag) == 1)
        text = text.replace(tag, value)
    return text


def verify():
    need(TEX.read_bytes() == render(load()).encode())


if __name__ == "__main__":
    print(render(load()), end="")
