"""Check three paired development studies and generate the anonymous address appendix."""

from hashlib import sha256
import json
from math import fsum

import archive_records as archive
from archive_records import DOMAINS, N, close, count, partition
from cycle_four_records import BASE, ROOT, need
from ridge_records import family
import service_cost_records as service

TEX = ROOT / "results/addresses.tex"
TEMPLATE = ROOT / "addresses_template.tex"
DOT, PROMPT, LEX = (p + "/result.json" for p in ("dot_code", "prompt_codes", "lexical_residual"))
DOT_PLAN, BUDGET, BOOK = "dot_code/DESIGN.md", "dot_code/BUDGET.md", "dot_code/training.json"
P_PLAN, TABLE, P_VAL = ("prompt_codes/" + p for p in (
    "DESIGN.md", "registration.json", "training-validation.json"))
L_PLAN, FIT, L_VAL = ("lexical_residual/" + p for p in (
    "DESIGN.md", "registration.json", "training-validation.json"))
SOURCES = {
    DOT_PLAN: "a3f0b16a018846408ade9554def483ad90d3f6c94a2d644557bb4c1ff0c55649",
    BUDGET: "a06b0415a71fc530617425fdcb2f14081e8003c2593654d05a643f9130ebc8fe",
    BOOK: "8340b20d245af917a85dd4bb96d7922dc3183ceb08951ca6603c6f84ba0c28c3",
    DOT: "d2fca7d4961b1f70b556db2165d38910b109b502d9b1d16e3181a0acad3820b5",
    P_PLAN: "43056aa4a37c358195a4097b3c8f1cd509b0e8440097986468cf04affa3b59c1",
    TABLE: "62561200204b43cd3aa254686fc100d69537028aaf034368784ba5d57a1a4ac3",
    P_VAL: "9f513210914a0ef6dc6bba33006018734723d4078fd21f9411a7882c2f2dba48",
    PROMPT: "acf6b7fdf2394f54d7863af952f0d62fb9cce2fa556cc7fe3675e31186c423da",
    L_PLAN: "d41cc6560ce9c57ad4d47178ba5b2ac711d6cec58b568c1c91634d6a3da67fc3",
    FIT: "70cde3643e3d1ab2a9657f8bc979b1e233d6570da1380903f20d09aadede6ac1",
    L_VAL: "7f8d0a753b29c87c498d086a1a106e615dfbcb904baa6e5733f4f9a282be8f1e",
    LEX: "929217a6be33c45c0801243e740e25496ad7d774685fca2700816fc37f297e82",
}
ARCHIVE, STREAM = archive.RESULT, service.SCORE
SHARED_PINS = {ARCHIVE: archive.SOURCES[ARCHIVE], STREAM: service.SOURCES[STREAM]}
SHARED = set(SHARED_PINS)
PATHS = {
    DOT: "RL RA R16 Q Cluster ClusterAll C2 C1 C4 C8 T Z A",
    PROMPT: "GL GS GR P1 PS B PF PR A",
    LEX: "GL GS PS C B A F",
}
PAIRS = {
    DOT: "RL-C2 C2-RA C2-Q Cluster-C2 ClusterAll-C2 T-C2 C2-Z Z-Q C1-C2 C4-C2 C8-C2 C2-A C2-R16",
    PROMPT: "GL-PS GS-PS P1-PS B-PS PS-PF PF-PR A-PR GL-PR GR-PR",
    LEX: "GL-A C-A B-A F-A GS-A PS-A GL-C GL-B",
}


def load():
    data = {}
    for key, pin in (SOURCES | SHARED_PINS).items():
        raw = (BASE / key).read_bytes()
        need(sha256(raw).hexdigest() == pin)
        data[key] = json.loads(raw) if key.endswith(".json") else raw.decode()
    return data


def digest(obj, compact=True):
    style = dict(separators=(",", ":")) if compact else dict(indent=2)
    raw = obj if type(obj) is str else json.dumps(obj, sort_keys=True, allow_nan=False, **style) + "\n"
    return sha256(raw.encode()).hexdigest()


def provenance(d):
    """Tie both short-window results and the archive to the same suffix identities."""
    dot, prior, stream = d[DOT], d[ARCHIVE], d[STREAM]
    for study in (DOT, PROMPT, LEX, STREAM):
        need(d[study]["panel_digest"] == prior["panel_digest"]
             and d[study]["linked_targets"] == prior["linked_targets"])
    book = d[BOOK]
    need(dot["reference"] == prior["binding"] and dot["frozen"] == SOURCES[BOOK]
         and dot["protocols"] == book["binding"] and dot["training"] == book["checks"]
         and book["documents"] == 192 and book["positions"] == 192 * 128
         and dot["measured"] == 64 and dot["replayed"] == 71 and dot["mode"] == "development")
    for name in (DOT_PLAN, BUDGET, ARCHIVE):
        need(dot["protocols"][name] == (SOURCES | SHARED_PINS)[name])
    c = dot["controls"]
    need(c["archive_invariant"] is True and c["checks"] == c["forecasts"] * len(c["pivots"]) == 49
         and c["expanded_dot_error"] <= 2e-6 and max(c["prefix_loss"], c["prefix_forecast"]) <= 2e-5)

    for key, old, fit, val in ((PROMPT, STREAM, TABLE, P_VAL), (LEX, PROMPT, FIT, L_VAL)):
        reg = d[key]["registration"]
        need(reg["previous"] == (SOURCES | SHARED_PINS)[old] and reg["controls"] == d[old]["proof"]
             and reg["registration"] == SOURCES[fit] == d[val]["binding"]["registration"]
             and reg["validation"] == SOURCES[val] and reg["documents"] == 64
             and reg["neural"] == 4096 and reg["history"] == reg["targets"] == N
             and reg["active"] == 256)
        for field, value in (("model", "F2"), ("step", 11778), ("seed", 42), ("positions", 10**10)):
            need(reg[field] == dot[field] == prior[field] == value)
        probes = d[key]["probes"]
        need(probes["edits"] == 70 and probes["predictions"] == 7050 and probes["maximum"] <= 1e-11)

    source, fit = d[TABLE]["source"], d[FIT]["binding"]["source"]
    training = fit["binding"]
    need(digest(source) == d[TABLE]["binding"] and source["sources"][P_PLAN] == SOURCES[P_PLAN]
         and source["model"] == book["model"] == training["checkpoint"]
         == prior["checkpoint"] == dot["checkpoint"]
         and source["frozen"] == stream["registration"]["fit"] == d[PROMPT]["registration"]["fit"]
         and training["lexical"] == d[PROMPT]["registration"]["heads"]["L"]
         and training["table"] == SOURCES[TABLE] and training["indices"] == source["order"]
         and training["training_neural"] == training["lexical_width"] == 16384
         and training["development_neural"] == 4096 and training["suffix"] == 256
         and training["fits"] == source["prompts"] == 192 and source["length"] == 16128
         and source["rows"] == 192 * 16128 and training["rows"] == 192 * 256)
    pv, lv = d[P_VAL]["binding"], d[L_VAL]["binding"]
    need(pv["partitions"] == lv["indices"] == [192, 240] and pv["traces"] == lv["sources"]
         and pv["teacher_length"] == 16128 and pv["local"] == 3840 and lv["nll"] == 48 * 256
         and lv["baseline"] == source["frozen"] and d[L_VAL]["suffixes"] != dot["linked_targets"])
    need(set(fit["folds"]) == {"L_even", "L_odd"})
    for fold in fit["folds"].values():
        need(fold["rows"] == 96 and fold["positions"] == 96 * 256 and fold["parameters"] == 40)
    fits = d[FIT]["fits"]
    need(set(fits) == {"aligned", "rotated", "control"}
         and d[FIT]["binding"]["parameters"] == 6 and d[FIT]["binding"]["penalty"] == .0001
         and len({f["coefficients"] for f in fits.values()}) == 3)
    for name, f in fits.items():
        need(f["parameters"] == 6 and f["rows"] == 192 and f["positions"] == 192 * 256
             and f["candidates"] == d[FIT]["binding"]["work"]["entries"]
             and f["coefficients"] == d[LEX]["registration"]["adjustments"][name])
        close(f["penalized"], f["loss"] + .00005 * f["norm"]**2)
    for plan, phrases in (
        (DOT_PLAN, ("two bits for each of 160", "6,144 earlier positions", "local opportunity")),
        (P_PLAN, ("1, 2–4 and 5–16", "3,840 prompt codes", "64-bit address")),
        (L_PLAN, ("same candidates as GL", "opposite parity", "cyclic left rotation", "A coefficients")),
    ):
        text = " ".join(d[plan].split())
        need(all(p in text for p in phrases))


def paired(d, key):
    """Reconstruct contrasts, critical radii and hit changes without per-history records."""
    result = d[key]
    panel = result["comparison"]
    pairs = PAIRS[key].split()
    family(panel, result["independent"], len(pairs))
    need(not panel["interactions"] and panel["critical"] > 0
         and [x["path"] for x in panel["losses"]] == PATHS[key].split())
    levels = {x["path"]: x for x in panel["losses"]}
    for r in levels.values():
        need(set(r["domains"]) == set(r["by_domain"]) == set(DOMAINS)
             and min(r["domains"].values()) >= 0
             and count(r["correct"], N) == sum(count(n, N // 4) for n in r["by_domain"].values()))
        close(r["mean"], fsum(r["domains"].values()) / 4)
    rows = {}
    for pair, e in zip(pairs, panel["effects"], strict=True):
        a, b = pair.split("-")
        need((e["left"], e["right"]) == (a, b))
        left, right = levels[a], levels[b]
        close(e["mean"], left["mean"] - right["mean"])
        radius = panel["critical"] * e["sd"]
        need(e["simultaneous"] == [e["mean"] - radius, e["mean"] + radius])
        partition(e, left["correct"], right["correct"], N, e["mean"])
        for dom in DOMAINS:
            close(e["domains"][dom], left["domains"][dom] - right["domains"][dom])
            partition(e["by_domain"][dom], left["by_domain"][dom],
                      right["by_domain"][dom], N // 4, e["domains"][dom])
        for field in ("fixed", "broken"):
            need(e[field] == sum(e["by_domain"][k][field] for k in DOMAINS))
        rows[pair] = e
    # A and B have different meanings in the two prompt studies.
    prior, names = {
        DOT: (ARCHIVE, "RL RA Q R16 Cluster ClusterAll"),
        PROMPT: (STREAM, "GL GS GR"),
        LEX: (PROMPT, "GL GS PS"),
    }[key]
    previous = {r["path"]: r for r in d[prior]["comparison"]["losses"]}
    need(all(levels[name] == previous[name] for name in names.split()))
    return rows


def decisions(d, studies):
    def check(key, expected):
        actual = d[key]["comparison"]["checks"]
        need(actual.keys() == expected.keys() and all(actual[k] is v for k, v in expected.items()))

    def gain(key, pair, margin=0.):
        e = studies[key][pair]
        return e["mean"] >= margin and e["simultaneous"][0] > 0.

    dot, prompt, lex = (studies[k] for k in (DOT, PROMPT, LEX))
    check(DOT, dict(improves=gain(DOT, "RL-C2", .010), retains=dot["C2-RA"]["simultaneous"][1] < .020,
                    address=dot["C2-Q"]["simultaneous"][1] < .020,
                    organization=all(gain(DOT, x, .005) for x in ("Cluster-C2", "ClusterAll-C2")),
                    alignment=gain(DOT, "T-C2", .005)))
    close(dot["C2-Q"]["mean"], dot["C2-Z"]["mean"] + dot["Z-Q"]["mean"])
    need(gain(DOT, "RL-C2", .010) and gain(DOT, "T-C2", .005)
         and all(dot[k]["simultaneous"][0] > .020 for k in ("C2-RA", "C2-Q"))
         and all(dot[k]["mean"] >= .005 and dot[k]["simultaneous"][0] < 0 < dot[k]["simultaneous"][1]
                 for k in ("Cluster-C2", "ClusterAll-C2")))

    primary = dict(lexical=gain(PROMPT, "GL-PS", .010),
                   retention=prompt["GS-PS"]["simultaneous"][0] > -.020,
                   hits=prompt["GL-PS"]["fixed"] >= prompt["GL-PS"]["broken"])
    check(PROMPT, dict(**primary, primary=all(primary.values()), history=gain(PROMPT, "P1-PS"),
                       alignment=gain(PROMPT, "B-PS", .005),
                       refinement=all(gain(PROMPT, x, .002) for x in ("PF-PR", "A-PR"))))
    need(not any(primary.values()) and prompt["GL-PS"]["simultaneous"][1] < 0
         and prompt["GS-PS"]["simultaneous"][1] < -.020)
    required = dict(lexical=gain(LEX, "GL-A", .010) and lex["GL-A"]["fixed"] >= lex["GL-A"]["broken"],
                    content=gain(LEX, "C-A", .005),
                    alignment=gain(LEX, "B-A", .005) and gain(LEX, "F-A"),
                    retention=lex["GS-A"]["simultaneous"][0] > -.020)
    excluded = lex["GL-A"]["simultaneous"][1] < .010
    check(LEX, dict(**required, advance=all(required.values()), excluded=excluded))
    need(not any(required.values()) and excluded and gain(LEX, "GL-A")
         and lex["GL-A"]["fixed"] > lex["GL-A"]["broken"] and lex["C-A"]["simultaneous"][1] < 0
         and lex["B-A"]["mean"] < .005 and gain(LEX, "F-A"))
    close(lex["GL-A"]["mean"], lex["GL-C"]["mean"] + lex["C-A"]["mean"])


def costs(d):
    """Count bytes and operations for the reported paths only."""
    old, width, axes, queries = 12288, 640, 160, 258
    payload = old * (axes * 2 // 8 + 1)
    book = 4 * (width * (axes + 1) + axes * (3 + 4)) + 8
    recent = 4096 * width * 2 + 16384 * 4
    cluster = (old // 32) * width * 2 + old // 4 + old
    need(d[DOT]["archive_bytes"]["C2"] == payload and d[BOOK]["checks"]["2"]["size"] == book
         and d[ARCHIVE]["archive_bytes"]["cluster"] == cluster)
    storage = (axes, payload, book, recent, payload + book + recent)
    work = (old * width * axes, queries * width * (axes + 1), queries * axes * 256, old * queries * 40)
    for row in (storage, work):
        need("| C2 | " + " | ".join(f"{x:,}" for x in row) + " |" in d[BUDGET])
    tables = 2 * (248070 + 3 * 4096 * 64)
    codes = 3840 * 8
    prompt, lex = d[PROMPT]["work"], d[LEX]["work"]
    need(tables == d[TABLE]["fit"]["bytes"] == prompt["shared_bytes"] == lex["shared_bytes"]
         and codes == lex["prompt_bytes"] and prompt["prompt_codes"] == 64 * 3840
         and prompt["active_codes"] == N and lex["coefficients"] == 6
         and lex["entries"] == prompt["counts"]["GL"]["entries"]
         and lex["breadth"] == prompt["counts"]["GL"]["max_width"] == 32)
    return dict(PAYLOAD=payload, BOOK=book, CLUSTER=cluster, GATHERS=work[-1],
                TABLES=tables, CODES=codes)


def validate(d):
    pins = SOURCES | SHARED_PINS
    need(d.keys() == pins.keys())
    provenance(d)
    studies = {key: paired(d, key) for key in PATHS}
    decisions(d, studies)
    sizes = costs(d)
    for key, pin in pins.items():
        need(digest(d[key], key in (ARCHIVE, DOT, BOOK)) == pin)
    return studies, sizes


def render(d):
    studies, sizes = validate(d)
    dot, prompt, lex = (studies[k] for k in (DOT, PROMPT, LEX))

    def row(effect, left, right):
        lo, hi = effect["simultaneous"]
        net = effect["fixed"] - effect["broken"]
        return (rf"{left} \(-\) {right} & \({effect['mean']:+.6f}\) & "
                rf"\([{lo:+.6f},{hi:+.6f}]\) & \({net:+d}\) \\")

    archive_rows = [
        row(dot["RL-C2"], "RL", "Code"),
        row(dot["C2-RA"], "Code", "RA"),
        row(dot["C2-Q"], "Code", "Q"),
        row(dot["Cluster-C2"], "Cluster", "Code"),
        row(dot["ClusterAll-C2"], "ClusterAll", "Code"),
        row(dot["T-C2"], "Rotated", "Code"),
    ]
    prompt_rows = [
        row(prompt["GL-PS"], "Lexical", "Predicted"),
        row(prompt["GS-PS"], "Neural", "Predicted"),
        row(lex["GL-A"], "Lexical", "Agreement"),
        row(lex["C-A"], "Lexical refit", "Agreement"),
        row(lex["B-A"], "Rotated, refit", "Agreement"),
        row(lex["F-A"], "Rotated, fixed", "Agreement"),
        row(lex["GS-A"], "Neural", "Agreement"),
    ]
    values = {name: f"{value:,}" for name, value in sizes.items()}
    values.update(ARCHIVE_ROWS="\n".join(archive_rows), PROMPT_ROWS="\n".join(prompt_rows),
                  PROJECT=f'{dot["Z-Q"]["mean"]:.6f}', QUANTIZE=f'{dot["C2-Z"]["mean"]:.6f}',
                  UPPER=f'{lex["GL-A"]["simultaneous"][1]:.6f}')
    text = TEMPLATE.read_text()
    for key, value in values.items():
        marker = "@" + key + "@"
        need(text.count(marker) == 1)
        text = text.replace(marker, value)
    need("@" not in text.replace("@{}", ""))
    return text


def verify():
    need(TEX.read_bytes() == render(load()).encode())


if __name__ == "__main__":
    print(render(load()), end="")
