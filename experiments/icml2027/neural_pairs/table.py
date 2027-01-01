"""Replay aggregate comparisons. The human-held digest is required."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
import re

PLAN = "bc48e4b643f99b55d9281f90605a9f0f8164e806b17f6b482d15795ac10add79"
CAPTURE = "654c4809cff6df945b616b9e198116e3562693407743cb441d5d05409e7dafa9"
HEADS = ("add", "squares", "aligned", "shifted", "cross",
         "pooled_add", "pooled_squares", "pooled_pair")
HEX = re.compile(r"[0-9a-f]{64}")


def need(value):
    if not value:
        raise ValueError("inconsistent aggregate")


def counts(s, keys, n):
    need(all(type(s[k]) is int and 0 <= s[k] <= n for k in keys))


def verify_panel(p, binding):
    n, g = (192, 12) if binding else (96, 24)
    scores = p["scores"]
    need(scores.keys() == set(HEADS))
    need(p["minus_aligned"].keys() == set(HEADS) - {"aligned"})
    for h, s in scores.items():
        need(s["rows"] == n and s["groups"] == g and
             s["accuracy"] == s["correct"]/n and
             all(0 <= s[k] and isfinite(s[k]) for k in ("nll", "median_abs_margin")))
        counts(s, ("correct", "strict", "near"), n)
        counts(s, ("complete", "complete_strict"), g)
        for complete, right in [("complete", "correct"), ("complete_strict", "strict")]:
            need(s[complete]*n//g <= s[right] <= n-(g-s[complete]))
        if binding:
            need(s["sets"] == 48)
            for key in ("fixed_archive", "fixed_question"):
                counts(s, (key,), 48)
                need(4*s["complete"] <= s[key] <= s["correct"]//4)
            for k, m in (("single", 192), ("double", 96)):
                a = s["name_changes"][k]
                need(a["edges"] == m)
                counts(a, ("changed", "both_correct"), m)
                need(a["both_correct"] <= (a["changed"] if k == "single" else m-a["changed"]))
        if h == "aligned":
            continue
        c = p["minus_aligned"][h]
        counts(c, ("positive", "negative", "near"), g)
        need(c["positive"] + c["negative"] <= g)
        need(isclose(c["mean"], s["nll"] - scores["aligned"]["nll"], abs_tol=1e-12))
        lo, hi = c["ci95"]
        need(isfinite(lo) and isfinite(hi) and lo <= hi)
        if c["positive"] == g:
            need(lo > 0)
        if c["negative"] == g:
            need(hi < 0)


def verify(r):
    need(r["version"] == 1 and r["capture"] == CAPTURE and r["plan"] == PLAN
         and r["seed"] == 42 and r["training_credit"] == 0 and r["rows"] == 1152
         and r["generated"] is True and r["fits"].keys() == set(HEADS))
    need(r["primary"] == ["binding", "minus_aligned", "pooled_pair"])
    need(r["checks"] == dict(permutations=24, singletons=3072))
    need(set(r["whitening"]) == {"raw", "pooled"})
    need(all(HEX.fullmatch(v) for v in r["whitening"].values()))
    need(len(set(f["digest"] for f in r["fits"].values())) == 8)
    for h, f in r["fits"].items():
        need(f["source"] == ("pooled" if h.startswith("pooled_") else "raw"))
        need(f["scalars"] == 96 * (17 if h.endswith("add") else 257))
        need(isfinite(f["fitted_nll"]) and f["fitted_nll"] >= 0 and HEX.fullmatch(f["digest"]))
    need(set(r["panels"]) == {"short", "long", "binding"})
    for name, p in r["panels"].items():
        verify_panel(p, name == "binding")
    return r


def label(h):
    return h.replace("_", " ").capitalize()


def interval(c):
    lo, hi = c["ci95"]
    return f"{c['mean']:+.6f} [{lo:+.6f}, {hi:+.6f}]"


def table(r, pin):
    verify(r)
    c = r["panels"]["binding"]["minus_aligned"]["pooled_pair"]
    output = [
        "# Reading pairs of frozen neural values", "",
        "[Design](DESIGN.md) · [Reproduction](README.md) · [Aggregate](result.json)", "",
        "The primary contrast, pooled pair minus aligned, was **" + interval(c)
        + f"** nats per answer. Aligned had lower loss on {c['positive']}/12 four-record layouts. "
          "All heads used one frozen P2 writer and one pass over 768 generated examples, "
          "with a separate 96-way softmax fit per head.", "",
        "## Four records at 1,280 visible positions", "",
        "Greedy scores the entire vocabulary. Strict requires the correct token to beat the "
        "other answer. Near counts absolute two-answer margins up to 1e-12. Complete means "
        "that all 16 greedy answers in a layout were correct. The relative loss is the "
        "row's NLL minus aligned NLL. Positive favors aligned.", "",
        "| Readout | NLL | Greedy /192 | Strict /192 | Near | Complete /12 | Relative loss [95%] | "
        "Layouts + / − |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    p = r["panels"]["binding"]
    for h in HEADS:
        s = p["scores"][h]
        c = p["minus_aligned"].get(h)
        sign = f"{c['positive']} / {c['negative']}" if c else "—"
        output.append(f"| {label(h)} | {s['nll']:.6f} | {s['correct']} | {s['strict']} | "
                      f"{s['near']} | {s['complete']} | {interval(c) if c else 'reference'} | {sign} |")
    output += ["", "## Changing names while keeping the archive fixed", "",
               "One changed name flips the correct token. Two changed names preserve it. "
               "A changed greedy answer can still be wrong. Both correct requires the "
               "two endpoints of an edge to be predicted correctly.", "",
               "| Readout | Fixed question /48 | Fixed archive /48 | One changed /192 | "
               "Both correct /192 | Two changed /96 | Both correct /96 | Median absolute margin |",
               "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for h in HEADS:
        s = p["scores"][h]
        a, b = [s["name_changes"][k] for k in ("single", "double")]
        output.append(f"| {label(h)} | {s['fixed_question']} | {s['fixed_archive']} | "
                      f"{a['changed']} | {a['both_correct']} | {b['changed']} | "
                      f"{b['both_correct']} | {s['median_abs_margin']:.6g} |")
    output += ["", "## Fitting and two-record comparisons", "",
               "Scalars count all fitted classifier coefficients including intercepts. "
               "They exclude the fixed reader and preprocessing. Each length reuses "
               "the same 24 question families. Counts give greedy correctness over "
               "96 questions and complete quartets over 24.", "",
               "| Readout | Scalars | Fit NLL | 640 NLL | Correct | Complete | 1,280 NLL | Correct | Complete |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for h in HEADS:
        f = r["fits"][h]
        row = f"| {label(h)} | {f['scalars']:,} | {f['fitted_nll']:.6f} |"
        for k in ("short", "long"):
            s = r["panels"][k]["scores"][h]
            row += f" {s['nll']:.6f} | {s['correct']} | {s['complete']} |"
        output.append(row)
    output += ["", "The intervals use 10,000 paired draws of whole layouts with one "
               "training seed. The [full record](result.json) includes two-record "
               "contrasts and margins. The pinned private features and scores reproduce "
               "the original template. The table checks aggregate arithmetic only. "
               "A fixed-slot advantage can come from a shortcut. New layouts, different "
               "slots and unfamiliar IDs all require separate checks. Neither the "
               "trained decoder nor the 10B-position models were improved here.", "",
               f"Aggregate SHA-256 `{pin}`"]
    return "\n".join(output)


def read(path, pin):
    data = path.read_bytes()
    need(sha256(data).hexdigest() == pin)
    return verify(json.loads(data))


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("path", type=Path)
    p.add_argument("--sha256", required=True)
    a = p.parse_args()
    print(table(read(a.path, a.sha256), a.sha256))
