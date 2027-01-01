"""Verify one witnessed public aggregate and print Markdown without fitting or Torch."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import exp, isclose, isfinite, log
from pathlib import Path
import re

from equality_probe import binding, design
from pair_access.lookup import direct
from pair_access.table import count, edges, keys, need, partition

from .layout import variants

PINS = {
    "design": "aa1d8b5dd5e923ef778bf6c9fb09e6c9c9e25a38c75c0efb158644d0090c651d",
    "two": "4a592027b12fae72442f73ba41776cc41f10a64aea326925b099619145e1b72b",
    "four": "5c121a4e348c0025d2f1daddb9742a572fa6518de235e2b91522731b551b3c9f",
}
MODES = {"add": "Additive", "aligned": "Aligned", "shifted": "Shifted", "cross": "Cross"}
PANELS = {"binding": "Original four", "640": "Two at 640", "1280": "Two at 1,280",
          "fresh": "Fresh", "common": "Common", "split": "Split", "unseen": "Unseen",
          "distractors": "Distractors"}
PAIRS = {"add_minus_aligned": ("add", "aligned"), "add_minus_cross": ("add", "cross"),
         "shifted_minus_aligned": ("shifted", "aligned")}


def _terms(prefix, addr):
    """Rebuild visits without the fitted feature code."""
    a, b = (prefix[p*16:p*16+16] if p >= 0 else b"" for p in addr)
    pairs = {(i, j): tuple(sorted((x, y))) for i, x in enumerate(a) for j, y in enumerate(b)}
    return dict(add=a+b, cross=pairs.values(),
                aligned=[t for (i, j), t in pairs.items() if i == j],
                shifted=[t for (i, j), t in pairs.items() if (j-i) % 16 == 1])


def _ledger(items):
    digest = sha256()
    seen = {m: set() for m in MODES}
    visits = dict.fromkeys(MODES, 0)
    coordinates = visits.copy()
    hits = 0
    selections = []
    for q, pages in items:
        digest.update(bytes.fromhex(q.digest()))
        for row in q.rows:
            prefix = row[:-32]
            addr = direct(prefix)
            hits += tuple(sorted(addr)) == pages
            selections.append(addr)
            for m, terms in _terms(prefix, addr).items():
                visits[m] += len(terms)
                coordinates[m] += len(set(terms))
                seen[m].update(terms)
    n = len(selections)
    work = {m: dict(rows=n, visits=visits[m], coordinates=coordinates[m],
                    visits_per_row=visits[m]/n, coordinates_per_row=coordinates[m]/n)
            for m in MODES}
    return dict(inventory=digest.hexdigest(), both_pages=hits, selections=selections, work=work,
                fitted={m: len(s) for m, s in seen.items()})


def expected():
    """Replay only the generated input identities, lexical oracle and feature counts."""
    need(design.inventory() == PINS["two"] and binding.inventory() == PINS["four"])
    out = {"fit": _ledger((design.quartet(True, i, 640), design.PAGES) for i in range(192))}
    for length in (640, 1280):
        out[str(length)] = _ledger((design.quartet(False, i, length), design.PAGES)
                                   for i in range(24))
    out["binding"] = _ledger((x.q, x.pages) for i in range(12) for x in binding.panel(i))
    generated = [variants(i) for i in range(12)]
    for name in sorted(PANELS.keys() - out.keys()):
        out[name] = _ledger((x.q, x.pages) for layout in generated for x in layout[name])
    need(out["fresh"]["selections"] == out["common"]["selections"] == out["split"]["selections"])
    return out


def _match(record, reference):
    for k, v in reference.items():
        need(type(record[k]) is type(v) and record[k] == v)


def _finite(x):
    need(type(x) is float and isfinite(x))
    return x


def _score(row, four):
    n, g = (192, 12) if four else (96, 24)
    extra = {"sets", "fixed_question", "fixed_archive", "name_changes"} if four else set()
    keys(row, extra | {"rows", "groups", "accuracy", "correct", "strict", "near_ties",
                      "nll", "geometric_probability", "complete", "complete_strict", "work"})
    _match(row, dict(rows=n, groups=g))
    c = count(row["correct"], n)
    s = count(row["strict"], c)
    near = count(row["near_ties"], n)
    # Only two classes receive positive target counts. All other logits stay
    # identical and negative. At least one trained class outranks them.
    need(c-s <= min(near, n//2) and _finite(row["accuracy"]) == c/n)
    partition(c, row["complete"], g, n//g)
    partition(s, row["complete_strict"], g, n//g)
    need(0 <= row["complete"] - row["complete_strict"] <= c-s)
    nll = _finite(row["nll"])
    need(nll >= 0 and nll >= max(n-s, near)*log(2)/n - 1e-12)
    need(isclose(_finite(row["geometric_probability"]), exp(-nll), rel_tol=1e-15))
    if four:
        edges(row)
        one, two = (row["name_changes"][k] for k in ("single", "double"))
        # Exactly one correct endpoint preserves the greedy answer on a
        # one-name edge and changes it on a two-name edge.
        need(one["changed"] == 192-2*c+2*one["both_correct"])
        need(two["changed"] == c-2*two["both_correct"])


def _contrasts(panel, groups):
    keys(panel["contrasts"], PAIRS)
    for name, (a, b) in PAIRS.items():
        row = panel["contrasts"][name]
        keys(row, ("mean", "positive", "negative", "tied"))
        p, m, t = (count(row[k], groups) for k in ("positive", "negative", "tied"))
        delta = _finite(row["mean"])
        scores = panel["scores"]
        need(p+m+t == groups and isclose(delta, scores[a]["nll"] - scores[b]["nll"],
                                        abs_tol=1e-13, rel_tol=1e-13))
        if not m:
            need(delta >= 1e-12*(p-t)/groups - 1e-15)
        if not p:
            need(delta <= 1e-12*(t-m)/groups + 1e-15)


def verify(data):
    keys(data, {*PINS, "version", "torch", "seed", "generated", "select", "training_credit",
                "primary", "checks", "fitting", "panels"})
    need(sha256(Path(__file__).with_name("DESIGN.md").read_bytes()).hexdigest() == PINS["design"])
    _match(data, dict(PINS, version="pair-probability-v1", primary="binding.add_minus_aligned",
                      generated=True, select=False, training_credit=0, seed=42))
    need(type(data["torch"]) is str and re.fullmatch(r"[0-9]+\.[0-9][a-zA-Z0-9+_.-]*", data["torch"]))
    checks = dict(direct=2112, audited_quartets=27, moves_verified=True)
    keys(data["checks"], checks)
    _match(data["checks"], checks)
    keys(data["panels"], PANELS)
    expected_counts = expected()
    fit = data["fitting"]
    digests = set()
    for name, block in {"fit": fit, **data["panels"]}.items():
        fitting = name == "fit"
        four = not fitting and name not in ("640", "1280")
        rows = 768 if fitting else 192 if four else 96
        ref = expected_counts[name]
        common = dict(rows=rows, audited_quartets=4 if four else 1,
                      inventory=ref["inventory"], both_pages=ref["both_pages"])
        keys(block, set(common) | ({"fits", "heads"} if fitting else {"scores", "contrasts"}))
        _match(block, common)
        heads = block["heads" if fitting else "scores"]
        keys(heads, MODES)
        for mode, record in heads.items():
            if fitting:
                _match(block, dict(fits=4))
                keys(record, ("updates", "fitted_coordinates", "scalars", "digest", "work"))
                size = ref["fitted"][mode]
                _match(record, dict(updates=192, fitted_coordinates=size, scalars=96*(size+1)))
                h = record["digest"]
                need(type(h) is str and re.fullmatch("[0-9a-f]{64}", h))
                digests.add(h)
            else:
                _score(record, four)
            keys(record["work"], ref["work"][mode])
            _match(record["work"], ref["work"][mode])
        if not fitting:
            _contrasts(block, 12 if four else 24)
            if fit["both_pages"] == 768:
                # Each token has equal counts for the two targets in every
                # training quartet, so their additive logits remain tied.
                _match(heads["add"], dict(correct=rows//2, strict=0, near_ties=rows,
                                          complete=0, complete_strict=0))
    need(len(digests) == 4)
    panels = data["panels"]
    for name in ("common", "split"):
        for m in (("add", "cross", "aligned") if name == "common" else ("add", "cross")):
            need(panels[name]["scores"][m] == panels["fresh"]["scores"][m])
        for k in (("add_minus_cross", "add_minus_aligned") if name == "common" else ("add_minus_cross",)):
            need(panels[name]["contrasts"][k] == panels["fresh"]["contrasts"][k])


def render(data):
    verify(data)
    fit = data["fitting"]
    panels = data["panels"]
    main = panels["binding"]["contrasts"]["add_minus_aligned"]
    lines = [
        "# Likelihood from two selected pages", "",
        "[Registered design](DESIGN.md) · [Reproduction](README.md)", "",
        "The primary additive minus aligned difference was "
        f"**{main['mean']:+.6f} nats per answer** on the 12 original four-record layouts. "
        f"Aligned had lower loss on {main['positive']}, higher loss on {main['negative']} "
        f"and tied on {main['tied']}. Each head received 192 steps on the same 768 generated "
        "examples with one 96-way cross-entropy update per quartet. No neural weights changed.", "",
        "## Probability and ranking", "",
        "NLL uses all 96 IDs. P is the geometric mean probability of the observed token. "
        "Greedy counts correct top IDs with ties going to the lowest ID. Strict counts rows "
        "where the target outranks the other frequent answer. Near counts absolute margins "
        "up to 1e-12, which can include strict wins. Complete requires success on every row "
        "in a group. Each two-record quartet has four rows and each four-record layout "
        "has 16 rows across four archive assignments and four questions.", "",
        "| Panel | Head | NLL | P | Greedy | Strict | Near | Complete | Complete strict |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, name in PANELS.items():
        for m, label in MODES.items():
            r = panels[k]["scores"][m]
            n, g = r["rows"], r["groups"]
            lines.append(f"| {name} | {label} | {r['nll']:.6f} | {r['geometric_probability']:.6f} | "
                         f"{r['correct']}/{n} | {r['strict']}/{n} | {r['near_ties']}/{n} | "
                         f"{r['complete']}/{g} | {r['complete_strict']}/{g} |")
    lines.extend(["", "## Matched loss comparisons", "",
                  "Each cell shows the first head's NLL minus the second's, followed by counts "
                  "of positive, negative and tied differences over whole layouts or quartets. "
                  "Positive favors the second head. Gains within 1e-12 of zero count as ties.", "",
                  "| Panel | Additive − aligned | Additive − cross | Shifted − aligned |",
                  "|---|---:|---:|---:|"])
    for k, name in PANELS.items():
        cells = [f"{x['mean']:+.6f} ({x['positive']}/{x['negative']}/{x['tied']})"
                 for x in (panels[k]["contrasts"][c] for c in PAIRS)]
        lines.append("| " + " | ".join([name, *cells]) + " |")
    lines.extend(["", "## Query changes at fixed archive", "",
                  "The first two counts require four correct answers at a fixed question or "
                  "archive. Each edge changes one name, flipping the target, or two names, "
                  "preserving it. Flips count changes to the greedy ID. Edges overlap.", "",
                  "| Panel | Head | Question | Archive | One name, flips | Both correct | Two names, flips | Both correct |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for k, name in PANELS.items():
        if k in ("640", "1280"):
            continue
        for m, label in MODES.items():
            r = panels[k]["scores"][m]
            a, b = (r["name_changes"][j] for j in ("single", "double"))
            lines.append(f"| {name} | {label} | {r['fixed_question']}/48 | {r['fixed_archive']}/48 | "
                         f"{a['changed']}/192 | {a['both_correct']}/192 | {b['changed']}/96 | "
                         f"{b['both_correct']}/96 |")
    lines.extend(["", "## Access and fit size", "",
                  "The four independent fits share one lexical selection per input. Allocated "
                  "FP64 scalars include 96 intercepts. Coordinates count the feature keys "
                  "encountered during fitting, including keys with zero final weight.", "",
                  "| Head | Coordinates | FP64 scalars | Fitting visits | Distinct per forward |",
                  "|---|---:|---:|---:|---:|"])
    for m, label in MODES.items():
        h = fit["heads"][m]
        w = h["work"]
        lines.append(f"| {label} | {h['fitted_coordinates']:,} | {h['scalars']:,} | "
                     f"{w['visits']:,} | {w['coordinates_per_row']:.2f} |")
    lines.extend(["", "The second column counts retrievals of both requested pages. Misses still "
                  "count toward scores. Each head shows mean visits / distinct active keys per "
                  "forward before weight lookup, including unseen keys. These counts omit "
                  "retrieval, sorting, softmax and update costs. They cannot establish speed.", "",
                  "| Panel | Both pages | Additive | Aligned | Shifted | Cross |",
                  "|---|---:|---:|---:|---:|---:|"])
    for k, name in {"fit": "Fitting", **PANELS}.items():
        r = fit if k == "fit" else panels[k]
        work = [r["heads" if k == "fit" else "scores"][m]["work"] for m in MODES]
        cells = [f"{w['visits_per_row']:.1f} / {w['coordinates_per_row']:.2f}" for w in work]
        lines.append(f"| {name} | {r['both_pages']}/{r['rows']} | " + " | ".join(cells) + " |")
    lines.extend(["", "## Scope and uncertainty", "",
                  "All four-record views use 1,280 visible tokens. Common moves both values to "
                  "the same new slot. Split moves them to different slots. Their preserved "
                  "feature counts give dependent checks. Unseen uses new value IDs with zero "
                  "fitted coefficients. Distractors adds both familiar IDs to each source page.", "",
                  "The original cases are reused development examples. Both lengths share 24 "
                  "two-record families. Fresh and its four variations share just 12 new layouts. "
                  "A single fixed seed gives no estimate of training variability. Paired counts "
                  "are descriptive. The aggregate cannot recover group loss dispersion or "
                  "support bootstrap intervals. No panel was used for model selection.", "",
                  "A high rank can coexist with low probability. Concentrating mass on two labels "
                  "can improve NLL even with ties. Familiar ID pairs permit memorization. This "
                  "synthetic readout bypasses the recurrent model and does not establish "
                  "natural-language transfer or long-context reasoning.", "",
                  f"The capture used PyTorch {data['torch']} on CPU. The report recomputes "
                  "2,112 lexical selections and feature counts from generated inputs. The "
                  "external digest binds the recorded fit fingerprints, scores and audit "
                  "counts for 27 quartets. Report replay performs no fitting or neural inference."])
    return "\n".join(lines) + "\n"


def report(path, pin):
    def unique(pairs):
        out = dict(pairs)
        need(len(out) == len(pairs))
        return out

    with Path(path).open("rb") as stream:
        raw = stream.read(1 << 20)
    need(len(raw) < 1 << 20 and sha256(raw).hexdigest() == pin)
    data = json.loads(raw, object_pairs_hook=unique)
    return render(data) + f"\nAggregate SHA-256 `{pin}`\n"


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False, description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(report(args.path, args.sha256), end="")
