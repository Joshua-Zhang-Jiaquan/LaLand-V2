"""Check the format-specific difficulty of a previously scored development panel."""

from collections import Counter
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIDTH = 524288
STEPS = (11770, 11778)
RELEASE = "48e2eef6d7a2ee5e257f5d14064535de99a4c039ae50f07c92a72bc409c75fbb"
DESIGN = "1520f6f32dbfae7f17e64549ceab1cc370cede4c705dcf24e3d0aac0f89ff612"
LABELS = ("exact", "removed", "latest", "unrelated")
LANGS = ("english", "chinese")


def need(ok):
    if not ok:
        raise ValueError("invalid development replay")


def digest(p):
    need(p.is_file() and not p.is_symlink())
    return sha256(p.read_bytes()).hexdigest()


def latest(visible):
    """Return four IDs as 16 bytes, or None. Only aligned little-endian uint32."""
    need(type(visible) is bytes and len(visible) % 4 == 0 and len(visible) >= 32)
    base = len(visible) - 32
    if base < 48:
        return None
    key = visible[base:]
    # A complete four-ID answer must precede the query. Exclude the query itself.
    limit = base - 16
    while True:
        pos = visible.rfind(key, 0, limit)
        if pos < 0:
            return None
        if pos % 4 == 0:
            return visible[pos + 32 : pos + 48]
        limit = pos + 31


def grade(prompts, targets, width):
    need(len(prompts) == len(targets) == 4 and width in (4096, WIDTH))
    need(all(type(y) is bytes and len(y) == 16 for y in targets))
    need(targets[0] == targets[1] and len(set(targets)) == 3)
    need(all(type(x) is bytes and len(x) == 4 * (WIDTH - 32) for x in prompts))
    results = Counter()
    for k, p, y in zip(LABELS, prompts, targets, strict=True):
        z = latest(p[-4 * (width - 32) :])
        results[k] = int(z == y)
        results["skip_" + k] = int(z is None)
        if k == "latest":
            results["stale"] = int(z == targets[0])
    results["net"] = results["exact"] - results["removed"]
    return results


def geometry():
    """Closed-form distances. All final-stage language groups have the same depths."""
    q = WIDTH - 40
    pos = [128 * ((2 * i + 1) * (WIDTH // 256 - 3) // 20) for i in range(10)]
    gaps = [q - (j + 12) for j in pos]
    need(min(gaps) > 262144)
    return dict(
        original=[min(gaps), max(gaps)], latest=128 - 8 - 12, unrelated=256 - 8 - 12
    )


def validate_levels(levels, n):
    fields = {*LABELS, *("skip_" + k for k in LABELS), "stale", "net"}
    need(type(levels) is dict and set(levels) == fields)
    for k, v in levels.items():
        need(type(v) is int and (-n if k == "net" else 0) <= v <= n)
    need(all(levels[k] + levels["skip_" + k] <= n for k in LABELS))
    need(levels["stale"] + levels["latest"] + levels["skip_latest"] <= n)
    need(levels["net"] == levels["exact"] - levels["removed"])
