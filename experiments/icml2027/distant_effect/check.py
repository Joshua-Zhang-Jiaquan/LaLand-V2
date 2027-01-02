"""Public arithmetic, consistency and decision checks. Standard library only."""

from math import fsum, isclose, isfinite, log
from re import fullmatch

VERSION = "distant-effect-v1"
PAIRS, TARGETS, DRAWS, SEED = 20, 256, 10000, 42
TOTAL = PAIRS * 2 * TARGETS
EPS, TOL = 1e-12, 2e-10
MODES = ("native", "recent", "full", "exchanged", "remote", "swapped", "fixed")
TERMS = {f"{a}_minus_{b}": (a, b) for a, b in (
    ("recent", "remote"), ("swapped", "remote"), ("full", "remote"),
    ("recent", "full"), ("exchanged", "full"), ("fixed", "remote"),
)}
PRIMARY = tuple(TERMS)[:3]
PINS = ("protocol", "source", "numerical", "inputs", "capture", "checkpoint", "parent")


def require(condition, message="invalid distant aggregate"):
    if not condition:
        raise ValueError(message)


def _keys(row, keys):
    require(type(row) is dict and row.keys() == set(keys), "missing or unexpected fields")


def metadata_check(metadata):
    _keys(metadata, PINS)
    require(all(type(h) is str and fullmatch("[0-9a-f]{64}", h) for h in metadata.values()),
            "invalid metadata digest")


def _number(x):
    require(type(x) is float and isfinite(x), "expected finite float")
    return x


def _count(x, maximum):
    require(type(x) is int and 0 <= x <= maximum, "invalid count")
    return x


def _close(x, expected):
    require(isclose(_number(x), expected, abs_tol=2e-12, rel_tol=2e-12),
            "contradictory aggregate")


def _vector(row, modes=False):
    _keys(row, MODES if modes else TERMS)
    for x in row.values():
        require(_number(x) >= 0 or not modes)
    if not modes:
        _close(row["recent_minus_full"], row["recent_minus_remote"] - row["full_minus_remote"])


def _contrasts(means, differences, excess):
    _vector(means, True)
    _vector(differences)
    for k, (a, b) in TERMS.items():
        _close(differences[k], means[a] - means[b])
    for k, worst in excess.items():
        require(means[k] - means["recent"] <= worst / TARGETS + 2e-12,
                "mean contradicts the prefix cap")


def _band(row):
    _keys(row, ("generator", "seed", "draws", "stratified", "quantile", "method",
                "bracket", "radius", "passed"))
    require(row["generator"] == "PCG64" and _count(row["seed"], SEED) == SEED
            and _count(row["draws"], DRAWS) == DRAWS and row["stratified"] is False
            and row["quantile"] == .95 and row["method"] == "linear")
    bracket = row["bracket"]
    require(type(bracket) is list and len(bracket) == 2)
    lo, hi = map(_number, bracket)
    require(0 <= lo <= hi and lo <= _number(row["radius"]) <= hi)
    _close(row["radius"], lo + ((DRAWS - 1)*.95 % 1) * (hi - lo))
    return row["radius"]


def _effect(key, row, radius):
    _keys(row, ("mean", "positive", "negative", "tied", "median", "excluded", "trimmed", "band95"))
    m, mid, trim = (_number(row[k]) for k in ("mean", "median", "trimmed"))
    pos, neg, tied = (_count(row[k], PAIRS) for k in ("positive", "negative", "tied"))
    n = _count(row["excluded"], 3)
    require(pos + neg + tied == PAIRS and n == min(3, pos))
    require((pos or m <= EPS) and (neg or m >= -EPS))
    require((pos <= PAIRS//2 or mid > EPS) and (neg <= PAIRS//2 or mid < -EPS))
    require(trim <= m + 2e-12 and (n or trim == m) and (pos > n or trim <= EPS + 2e-12))
    if key in PRIMARY:
        band = row["band95"]
        require(type(band) is list and len(band) == 2 and all(_number(v) == w
                for v, w in zip(band, (m-radius, m+radius), strict=True)), "wrong band")
    else:
        require(row["band95"] is None, "unexpected descriptive interval")
    return m


def _cell(row):
    _keys(row, ("targets", "fraction", "direct", "target_votes", "conditional", "contribution"))
    n = _count(row["targets"], TOTAL)
    hits = _count(row["direct"], n)
    require(hits <= _count(row["target_votes"], 4*hits))
    require(_number(row["fraction"]) == n/TOTAL)
    _vector(row["contribution"])
    if n:
        _vector(row["conditional"])
        for k in TERMS:
            _close(row["contribution"][k], row["conditional"][k] * n/TOTAL)
    else:
        require(row["conditional"] is None and all(x == 0. for x in row["contribution"].values()))


def _partition(whole, parts):
    for name in ("targets", "direct", "target_votes"):
        require(whole[name] == sum(row[name] for row in parts), "inconsistent support counts")
    for k in TERMS:
        _close(whole["contribution"][k], fsum(row["contribution"][k] for row in parts))


def _coverage(data, means, inactive):
    _keys(data, ("by_length", "support"))
    lengths, support = data["by_length"], data["support"]
    _keys(lengths, map(str, range(5)))
    _keys(support, ("active", "direct", "missed", "no_direct"))
    for cell in (*lengths.values(), *support.values()):
        _cell(cell)
    off, active, direct, miss = lengths["0"], support["active"], support["direct"], support["missed"]
    require(off["targets"] + active["targets"] == TOTAL and off["direct"] == miss["direct"] == 0
            and direct["targets"] == direct["direct"])
    _partition(active, [lengths[str(k)] for k in range(1, 5)])
    _partition(active, [direct, miss])
    _partition(support["no_direct"], [miss, off])
    for k in TERMS:
        _close(means[k], off["contribution"][k] + active["contribution"][k])
    if off["targets"]:
        c = off["conditional"]
        require(abs(c["recent_minus_remote"]) <= inactive["remote"] + 2e-12
                and abs(c["fixed_minus_remote"] - c["recent_minus_remote"])
                <= inactive["fixed"] + 2e-12)
    else:
        require(all(x == 0 for x in inactive.values()))


def verify(result, metadata=None):
    """Validate a complete public result and optionally require independent provenance pins."""
    _keys(result, ("version", "metadata", "pairs", "parents", "targets", "means", "domains",
                   "effects", "simultaneous", "bounds", "coverage"))
    metadata_check(result["metadata"])
    if metadata is not None:
        metadata_check(metadata)
        require(metadata == result["metadata"], "different metadata")
    require(result["version"] == VERSION and _count(result["pairs"], PAIRS) == PAIRS
            and _count(result["parents"], 40) == 40 and _count(result["targets"], TOTAL) == TOTAL)
    bounds = result["bounds"]
    _keys(bounds, ("max_prefix_excess", "inactive_max_abs"))
    worst, inactive = bounds["max_prefix_excess"], bounds["inactive_max_abs"]
    _keys(worst, ("remote", "swapped"))
    _keys(inactive, ("remote", "fixed"))
    require(all(0 <= _number(v) <= log(2.) + TOL for v in worst.values()))
    require(all(0 <= _number(v) <= TOL for v in inactive.values()))
    radius = _band(result["simultaneous"])
    _keys(result["effects"], TERMS)
    differences = {k: _effect(k, row, radius) for k, row in result["effects"].items()}
    decision = all(differences[k] - radius > 0 for k in PRIMARY)
    require(result["simultaneous"]["passed"] is decision, "wrong strict joint decision")
    _contrasts(result["means"], differences, worst)
    domains = result["domains"]
    _keys(domains, ("zh", "math"))
    for name, n in (("zh", 1), ("math", 19)):
        row = domains[name]
        _keys(row, ("pairs", "targets", "means", "differences"))
        require(_count(row["pairs"], PAIRS) == n and _count(row["targets"], TOTAL) == n*512)
        _contrasts(row["means"], row["differences"], worst)
    for key, sums in (("means", result["means"]), ("differences", differences)):
        for k, total in sums.items():
            _close(total, fsum(x["pairs"] * x[key][k] for x in domains.values()) / PAIRS)
    _coverage(result["coverage"], differences, inactive)
    return result
