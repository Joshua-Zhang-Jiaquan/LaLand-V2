"""Small independent first/remaining score check using only the standard library."""

from hashlib import sha256
import json
from math import exp, fsum, isclose, log1p
from pathlib import Path

ORIGINAL = {
    "F1": "ec90f170300cd5a366597c732fbe832c821a1e105f715c366655289baa9eb731",
    "F2": "7ef66c5710623c529ce1be6fbab29cab40edab16793f984998d82e754c967d9c",
}


def need(test, why):
    if not test:
        raise ValueError(why)


def score(a, b):
    """Return minus log of 0.5 exp(-a) plus 0.5 exp(-b), evaluated in log space."""
    return (a + b) / 2 - log1p(exp(-abs(a - b))) - abs(a - b) / 2 + log1p(1.0)


def average(folder, arm):
    h = sha256()
    base = Path(__file__).parent.parent / "remote_cues" / "evidence"
    path = base / f"{arm.lower()}-2048.json"
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == ORIGINAL[arm], "earlier evidence changed")
    reference = json.loads(raw)
    names = ["bind.json"] + [f"doc-{k:03d}.json" for k in range(236)]
    need(not folder.is_symlink() and folder.is_dir(), "bad folder")
    need({p.name for p in folder.glob("*.json")} == set(names), "incomplete scores")
    scores = {key: [] for key in ("short", "native")}
    for i, name in enumerate(names, start=-1):
        path = folder / name
        need(path.is_file() and not path.is_symlink(), "bad receipt")
        raw = path.read_bytes()
        h.update(f"{sha256(raw).hexdigest()}  {name}\n".encode())
        item = json.loads(raw)
        if i < 0:
            need(item == reference["binding"], "reference mismatch")
            continue
        need(item["ordinal"] == i, "wrong order")
        data = item["data"]
        need(len(data["mean"]) == len(data["first"]) == 8, "bad panel")
        for means, firsts in zip(data["mean"], data["first"], strict=True):
            for key, idx in (("short", 0), ("native", 1)):
                a, b = means[idx]
                c, d = firsts[idx]
                full = score(32 * a, 32 * b)
                start = score(c, d)
                need(start <= full + 1e-10, "invalid loss")
                scores[key].append((a, b, full / 32, a - full / 32, c - start))
    need(h.hexdigest() == reference["receipt"], "receipt mismatch")
    results = {}
    for k, values in scores.items():
        need(len(values) == 1888, "incorrect denominator")
        a, b, h, delta, initial = [fsum(z) / len(z) for z in zip(*values, strict=True)]
        results[k] = dict(
            trained=a,
            vocabulary=b,
            mixture=h,
            gain=delta,
            first_gain=initial,
            later_gain=(32 * delta - initial) / 31,
        )
    return results


def verify(values, outcomes):
    for k in ("short", "native"):
        for group, ref_key, new_key in (
            ("all", "trained", "trained"),
            ("all", "vocabulary", "vocab"),
            ("all", "mixture", "mixture"),
            ("all", "gain", "gain"),
            ("first", "first_gain", "gain"),
            ("later", "later_gain", "gain"),
        ):
            estimate = outcomes[group][k + "_" + new_key]["estimate"]
            need(
                isclose(values[k][ref_key], estimate, rel_tol=0.0, abs_tol=1e-11),
                "different average",
            )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, choices=("F1", "F2"))
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    result = average(args.private, args.arm)
    if args.summary:
        doc = json.loads(args.summary.read_bytes())
        need(doc["arm"] == args.arm and doc["step"] == 2048, "different result")
        verify(result, doc["results"]["effects"])
    print(json.dumps(result, sort_keys=True, allow_nan=False))
