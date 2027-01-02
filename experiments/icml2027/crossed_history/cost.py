"""Aggregate the recorded offline work of the crossed-history comparison."""

from collections.abc import Mapping
from math import fsum, isfinite
import re
from statistics import median

__all__ = ["summarize", "render"]

_DOCS, _N, _FULL, _LOCAL = 64, 256, 16384, 4096
_TARGETS = _DOCS * _N
_GATES = ("L", "Z", "U", "A", "P")
_STAGES = ("capture", "copy", "source", "lexical", "shared", *_GATES)
_COPY = ("exact", "short", "empty", "ambiguous")
_EPS = 2e-10


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _keys(row, names):
    _need(isinstance(row, Mapping) and set(row) == set(names), "incomplete ledger fields")


def _integer(x, high, low=0):
    _need(type(x) is int and low <= x <= high, "invalid work count")


def _number(x):
    _need(type(x) in (int, float) and isfinite(x), "invalid measurement")
    return x


def _work(w):
    _keys(w, ("unique", "known", "lexical", "copy"))
    u = w["unique"]
    _integer(u, _FULL - 1, 1)
    # The last visible vocabulary has u words. Each step can add at most one.
    lo = sum(max(1, u - j) for j in range(_N))
    hi = sum(min(u, t) for t in range(_FULL - _N, _FULL))
    _integer(w["known"], hi, lo)
    _integer(w["lexical"], _N * 24)
    c = w["copy"]
    _keys(c, _COPY)
    for k in _COPY:
        _integer(c[k], _N)
    _need(c["exact"] + c["short"] + c["empty"] == _N, "invalid copy coverage")


def _gate(g, stage, i, known):
    _keys(g, ("digest", "rows", "all_words", "old_words", "all_mass", "old_mass",
              "columns", "compared"))
    _need(isinstance(g["digest"], str) and re.fullmatch("[0-9a-fA-F]{64}", g["digest"]),
          "invalid gate digest")
    full = stage in ("A", "P")
    width = _FULL if full else _LOCAL
    _integer(g["columns"], width, width)
    _need(g["compared"] is (full and i == 0), "wrong full-key comparison witness")

    affected, words, old = g["rows"], g["all_words"], g["old_words"]
    _integer(affected, _N)
    _integer(words, known, max(0, known - 62 * _N))
    _integer(old, min(words, affected * (_FULL - width)), affected)
    total, missing = _number(g["all_mass"]), _number(g["old_mass"])
    _need(0 <= total <= _N + _EPS and 0 <= missing <= min(total, affected) + _EPS
          and (words == 0) == (total == 0) and (old == 0) == (missing == 0)
          and (words != old or abs(total - missing) <= _EPS), "inconsistent residual mass")


def _memory(width):
    # Same dimensions as semantic_crop.memory. No numerical library is needed.
    return dict(width=width, ids=_FULL * 4, earlier_ids=(_FULL - _LOCAL) * 4,
                bf16=width * 640 * 2, earlier_bf16=(width - _LOCAL) * 640 * 2,
                expanded=width * 640 * 4, address_cells=(_N + 2) * width,
                opportunity_cells=_N * width, similarity_macs=(2 * _N + 2) * width * 640,
                visible_positions=sum(range(width - _N, width)))


def _gates(entries):
    counts = {k: sum(x[k] for x in entries) for k in ("rows", "all_words", "old_words")}
    total, missing = (fsum(x[k] for x in entries) for k in ("all_mass", "old_mass"))
    return dict(**counts, columns=entries[0]["columns"], comparisons=sum(x["compared"] for x in entries),
                all_mass=total, old_mass=missing, mean_all_mass=total / _TARGETS,
                mean_old_mass=missing / _TARGETS)


def summarize(rows):
    """Validate 64 ordered mappings. Return only pooled values and fixed dimensions."""
    rows = tuple(rows)
    _need(len(rows) == _DOCS, "expected 64 complete documents")
    for i, row in enumerate(rows):
        _keys(row, ("index", "times", "work", "gates"))
        _integer(row["index"], i, i)
        _keys(row["times"], _STAGES)
        for pair in row["times"].values():
            _need(type(pair) is list and len(pair) == 2 and all(_number(t) > 0 for t in pair),
                  "expected positive wall and CPU seconds")
        _work(row["work"])
        g = row["gates"]
        _keys(g, _GATES)
        for stage in _GATES:
            _gate(g[stage], stage, i, row["work"]["known"])
        _need(g["L"] == g["Z"] == g["U"], "local support or starting distribution changed")

    times = {}
    for stage in _STAGES:
        times[stage] = {}
        for col, name in enumerate(("wall", "cpu")):
            values = [x["times"][stage][col] for x in rows]
            times[stage][name] = dict(total=fsum(values), median=median(values))
    work = {}
    for k in ("unique", "known", "lexical"):
        values = [x["work"][k] for x in rows]
        work[k] = dict(total=sum(values), median=median(values))
    work["copy"] = {k: sum(x["work"]["copy"][k] for x in rows) for k in _COPY}
    gates = {s: _gates([x["gates"][s] for x in rows]) for s in _GATES}
    return dict(documents=_DOCS, targets=_TARGETS, times=times, work=work, gates=gates,
                memory=dict(local=_memory(_LOCAL), archived=_memory(_FULL)))


def render(summary):
    """Format only the prescribed aggregate counts, stage timings and fixed work."""
    w, g, mem = summary["work"], summary["gates"], summary["memory"]
    lines = [
        "# Offline work and missing semantic addresses", "",
        f"The ledger covers {summary['documents']} matched development histories with "
        f"{summary['targets']:,} scored targets. All crossed readers keep the 16K word history. "
        "The local path uses 4K neural states. Archive and rotation both require earlier "
        "neural computation to supply the additional 12,288 states.", "",
        "## Work per history", "",
        "| Quantity | Local | Archive or rotation |",
        "|---|---:|---:|",
    ]
    for k, name in (("ids", "Full ID bytes"), ("earlier_ids", "Earlier ID bytes"),
                    ("bf16", "BF16 key bytes"), ("earlier_bf16", "Earlier BF16 key bytes"),
                    ("expanded", "Expanded FP32 bytes"),
                    ("visible_positions", "Eligible query and earlier position pairs"),
                    ("address_cells", "Address matrix cells"),
                    ("opportunity_cells", "Opportunity matrix cells"),
                    ("similarity_macs", "Similarity multiply-accumulates")):
        lines.append(f"| {name} | {mem['local'][k]:,} | {mem['archived'][k]:,} |")
    lines += [
        "", "Earlier bytes are included in the corresponding full buffers. Eligible positions "
        "sum the visible prefix lengths at the 256 predictions. The two dense products use "
        "258 and 256 rows respectively, including masked cells, at width 640. The figures "
        "exclude other work such as projections, lexical indexing and vocabulary scoring. "
        "Buffer sizes do not measure peak memory.", "",
        "## Lexical work", "",
        "| Count | Panel total | Median per history |", "|---|---:|---:|",
    ]
    for k, name in (("unique", "Distinct IDs at the final prediction"),
                    ("known", "Visible word columns summed over predictions"),
                    ("lexical", "Nonpadding successor matches")):
        lines.append(f"| {name} | {w[k]['total']:,} | {w[k]['median']:,.1f} |")
    c = w["copy"]
    lines += [
        "", "Distinct IDs are counted separately within each history. The calibrated lookup "
        f"used {c['exact']:,} exact and {c['short']:,} short matches, with {c['empty']:,} "
        f"empty lookups. Rounding left {c['ambiguous']:,} ambiguous top-one decisions.", "",
        "## Starting residual probabilities", "",
        "Count each prediction and residual word slot once per setting. Missing slots are "
        "previously seen words absent from both semantic addresses. Mass columns average "
        "the starting probabilities over all targets, including zeros. L, Z and U have "
        "identical starting support and masses, so their counts are shown together.", "",
        "| Keys | Affected rows | Residual slots | Missing slots | Mean residual mass | "
        "Mean missing mass | Full-key checks |", "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for stage, name in (("L", "Local"), ("A", "Archive"), ("P", "Rotation")):
        r = g[stage]
        lines.append(f"| {name} | {r['rows']:,} | {r['all_words']:,} | {r['old_words']:,} | "
                     f"{r['mean_all_mass']:.8f} | {r['mean_old_mass']:.8f} | {r['comparisons']} |")
    lines += [
        "", "The [missing-address rule](MISSING.md) uses a share of 1/2 in L, "
        "with Z and U checking 0 and 1. Only the missing share feature changes. "
        "The residual normalization can also shift probability on supported words.", "",
        "## Offline increments in seconds", "",
        "| Stage | Wall total | Wall median | CPU total | CPU median |", "|---|---:|---:|---:|---:|",
    ]
    for stage in _STAGES:
        t = summary["times"][stage]
        values = (t[clock][stat] for clock in ("wall", "cpu") for stat in ("total", "median"))
        lines.append(f"| {stage} | " + " | ".join(f"{v:.6f}" for v in values) + " |")
    lines += [
        "", "Medians are across all histories. Each of L, Z, U, A and P includes both "
        "contextual readers and their controls. A uses archived keys and P rotates them. "
        "The first history includes extra verification. Wall increments include checks "
        "and contention from other work. These measurements cannot establish per-reader "
        "latency, a serving speedup or constant memory.", "",
    ]
    return "\n".join(lines)
