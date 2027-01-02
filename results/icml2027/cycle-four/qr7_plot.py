"""Plot time-aligned QR7 development measurements from aggregate counts alone."""
from argparse import ArgumentParser
from csv import DictReader
from pathlib import Path
from statistics import mean
from math import isclose, isfinite
from hashlib import sha256

ARMS = ("F1", "F2", "H1", "H2")
COLORS = ("#057765", "#3062ab", "#8d536d", "#b8511e")
CUTOFF = 56576
CSV = Path(__file__).with_name("qr7-development.csv")
PIN = "fb37c23afe466e449ef677cb2d1bfcbad732f303f198aefb4872469bf604ec1b"


CUTS = {
    56576: (CSV, PIN),
    61440: (CSV.parent / "qr7-61440" / CSV.name, "ed77026b63198792be3e75b2b47a7f1137b641dd4c7f986d569674c67bc80b3c"),
}


def load(cutoff=CUTOFF):
    path, expected = CUTS[cutoff]
    steps = [0, 16, 64, *range(256, cutoff + 1, 256)]
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("unexpected aggregate file")
    rows = {k: [] for k in ARMS}
    with path.open(encoding="utf8", newline="") as file:
        for row in DictReader(file):
            entries = rows[row["arm"]]
            step = int(row["step"])
            if step != steps[len(entries)] or int(row["processed_positions"]) != step * 524288:
                raise ValueError("unmatched update")
            scores = []
            for key in ("cold", "adaptive"):
                a, b, c, d = [int(row[f"{key}_{n}"]) for n in
                              ("indirect_correct", "literal_correct", "wrong", "ordinary_wrong")]
                if min(a, b, c, d) < 0 or a > 515 or b > 509 or a + b + c > 1024 or d > 130048:
                    raise ValueError("invalid counts")
                scores.append((a + b - 3 * c - 6 * d) / 1024)
                if scores[-1] != float(row[key + "_score"]):
                    raise ValueError("changed penalties")
            score = (3 * scores[0] + 2 * scores[1]) / 5
            if not isclose(float(row["weighted_score"]), score, abs_tol=1e-15):
                raise ValueError("changed score")
            if step and step % 256 == 0:
                for field in ("training_text", "training_answer", "training_gate"):
                    if not isfinite(float(row[field])) or float(row[field]) < 0:
                        raise ValueError("invalid loss")
            entries.append(score)
    if any(len(v) != len(steps) for v in rows.values()):
        raise ValueError("incomplete record")
    return {k: v[3:] for k, v in rows.items()}


def draw(rows):
    cutoff = 256 * len(rows["F1"])
    if cutoff not in CUTS or any(len(rows[arm]) * 256 != cutoff for arm in ARMS):
        raise ValueError("wrong trajectory length")
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="620" viewBox="0 0 1100 620" role="img">',
             f'<title>QR7 development scores through update {cutoff:,}</title>',
             '<desc>F1 improves near the end. H2 was ahead early. The four latest 32-check averages remain negative.</desc>',
             '<rect width="1100" height="620" fill="#fff"/>',
             '<g font-family="DejaVu Sans,Arial,sans-serif" fill="#193147">']

    def text(x, y, value, size=15, weight=400, color="#193147", anchor="start"):
        parts.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                     f'font-weight="{weight}" text-anchor="{anchor}">{value}</text>')

    text(44, 42, "LaLand V2   /   QR7   /   DEVELOPMENT", 14, 700, "#526881")
    headline = ("F1 improved late as false copies fell" if cutoff == CUTOFF else
                "F1 leads the last 32 checks")
    text(44, 84, headline, 32, 700)
    text(44, 116, "All four recent averages remain below the score for declining every request.", 19)
    left, right, top, bottom = 109, 825, 158, 492
    last = len(rows["F1"])
    x = lambda i: left + i / last * (right - left)
    y = lambda v: top + (.2 - v) / 1.6 * (bottom - top)
    parts.append(f'<rect x="{x(last - 32)}" y="{top}" width="{right - x(last - 32)}" '
                 f'height="{bottom - top}" fill="#f0f4f7"/>')
    for tick in (.2, 0., -.2, -.4, -.6, -.8, -1., -1.2, -1.4):
        p = y(tick)
        color = "#748a9f" if tick == 0 else "#e3e9ef"
        parts.append(f'<path d="M{left},{p}H{right}" stroke="{color}" stroke-width="1.4"/>')
        text(left - 13, p + 5, f"{tick:.1f}", 15, 400, "#43596e", "end")
    for t in (0, 10000, 20000, 30000, 40000, 50000, cutoff):
        text(x(t / 256), bottom + 23, f"{t:,}", 14, 400, "#43596e", "middle")
    text(860, 175, "Last 32 checks", 16, 700)
    text(860, 199, "Mean score", 14, 400, "#43596e")
    for i, (k, col) in enumerate(zip(ARMS, COLORS)):
        a = rows[k]
        vals = [(x(j), y(mean(a[j-16:j]))) for j in range(16, last + 1)]
        if not all(top <= yy <= bottom for _, yy in vals):
            raise ValueError("chart range")
        points = " ".join(f"{xx:.2f},{yy:.2f}" for xx, yy in vals)
        parts.append(f'<polyline points="{points}" fill="none" stroke="{col}" '
                     'stroke-linejoin="round" stroke-width="3.1"/>')
        py = 235 + 43 * (0, 1, 3, 2)[i]
        text(861, py, k, 19, 700, col)
        text(1019, py, f"{mean(a[-32:]):+.4f}", 19, 700, col, "end")
    text(44, 562, "Curves show the trailing 16 checks. Every check reuses the same 1,024 questions.", 16)
    text(44, 589, "The shaded interval contains the final 32 checks. This retrieval score includes penalties for incorrect copies.", 15, 400, "#43596e")
    parts.append("</g></svg>")
    return "\n".join(parts)


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("--step", type=int, choices=sorted(CUTS), default=CUTOFF)
    print(draw(load(parser.parse_args().step)))
