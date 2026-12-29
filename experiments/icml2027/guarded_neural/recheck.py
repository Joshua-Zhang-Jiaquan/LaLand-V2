"""A second calculation of all active and total contrasts from sealed document sums."""

import math
import numpy as np


def compare(x, y):
    if not math.isclose(x, y, rel_tol=0, abs_tol=1e-11):
        raise ValueError("independent estimate mismatch")


def audit(rows, result):
    """Gather direct samples of per-document differences, without multiplicity weights."""
    rng = np.random.default_rng(20261229)
    resample = rng.integers(0, 64, (4, 10000, 64))
    names = ("neural", "original", "guarded", "shuffle")
    shifts = []
    checked = 0
    bounds = {}
    hit_diff = {}

    def confirm(record, x, groups):
        direct = []
        for k in groups:
            part = x[64 * k : 64 * (k + 1)]
            direct.append(part[resample[k]].mean(axis=1))
        merge = np.mean(direct, axis=0)
        compare(
            record["change"],
            math.fsum(float(x[i]) for k in groups for i in range(k * 64, k * 64 + 64))
            / (64 * len(groups)),
        )
        merge.sort()
        for p, reported in zip((0.025, 0.975), record["interval95"], strict=True):
            rank = 9999 * p
            i = int(rank)
            direct_endpoint = float(merge[i] + (rank - i) * (merge[i + 1] - merge[i]))
            compare(reported, direct_endpoint)
        return direct_endpoint

    for cap in ("4096", "16384"):
        docs = [entry for r in rows for entry in r[cap]["results"]]
        active = np.array([d["active"] for d in docs])
        full = np.array([[v + d["inactive"] for v in d["active"]] for d in docs])
        shifts.append(full / 256)
        rec = result["lengths"][cap]
        for name in names:
            for key in ("hits", "wins", "losses", "changed"):
                count = sum(d["top"][name][key] for d in docs)
                if rec["top"][name][key] != count:
                    raise ValueError("top counter drift")
        hit_diff[cap] = sum(
            d["top"]["guarded"]["hits"] - d["top"]["original"]["hits"] for d in docs
        )
        groups = [(tuple(range(4)), rec["overall"])]
        groups.extend(
            ((k,), rec["domains"][name])
            for k, name in enumerate(("english", "chinese", "math", "qa"))
        )
        for chosen, cell in groups:
            for item, data, n in (("all", full, 256), ("active", active, 32)):
                for i, arm in enumerate(names):
                    compare(
                        cell[item]["means"][arm],
                        math.fsum(data[j, i] for k in chosen for j in range(k * 64, k * 64 + 64))
                        / (n * 64 * len(chosen)),
                    )
                    if i != 2:
                        point = cell[item]["guarded_minus"][arm]
                        end = confirm(point, (data[:, 2] - data[:, i]) / n, chosen)
                        if item == "all" and len(chosen) == 4:
                            bounds[cap, arm] = end
                            # A tolerance on numeric summaries cannot excuse a flipped decision.
                            if arm == "neural":
                                consistent = (end <= 0.001) == (point["interval95"][1] <= 0.001)
                            else:
                                consistent = cap != "16384" or (end < 0) == (
                                    point["interval95"][1] < 0
                                )
                            if not consistent:
                                raise ValueError("disputed threshold")
                        checked += 1
    for i, name in enumerate(names):
        confirm(
            result["short_minus_full"][name], shifts[0][:, i] - shifts[1][:, i], tuple(range(4))
        )
        checked += 1
    passed = all(bounds["16384", k] < 0 for k in ("original", "shuffle"))
    eligible = passed and all(
        bounds[n, "neural"] <= 0.001 and hit_diff[n] >= 0 for n in ("4096", "16384")
    )
    if passed is not result["primary_passed"] or eligible is not result["consider_generation"]:
        raise ValueError("decision drift")
    if checked != 64:
        raise ValueError("incomplete paired interval inventory")
    return checked
