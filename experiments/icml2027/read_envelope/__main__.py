"""Generate the five schedule projections and a small exact example."""

from fractions import Fraction as F
from . import count, envelope, signs


def render():
    yield "# How many background pages can receive a concentrated linear read?"
    yield ""
    yield "These are mathematical upper bounds for the last 32-token block of each scheduled width. They describe one fixed prefix with positive additive writes in exact arithmetic. They give no estimate of actual answers, loss or retrieval accuracy. [Proof and assumptions](README.md)"
    yield ""
    yield "Each row assumes the latest page and two valid lexical pages are already in exact attention. Percentages divide the upper bound on qualifying pages by the number remaining. The bounds need not be tight. Each page may have a different best query, slot, round and KV head."
    yield ""
    yield "| Total positions | Background pages | At least 1% | At least 5% | At least 10% | At least 25% |"
    yield "|---:|---:|---:|---:|---:|---:|"
    for width in (16384, 65536, 131072, 262144, 524288):
        n = (width - 32) // 16 - 3
        cells = [f"{width:,}", f"{n:,}"]
        for denominator in (100, 20, 10, 4):
            total = count(n, 64, 2, 0, F(1, denominator), strict=True)
            cells.append(f"{total:,} ({total/n:.2%})")
        yield "| " + " | ".join(cells) + " |"
    yield ""
    n = (524288 - 32) // 16 - 1
    relaxed = count(n, 64, 2, 2, F(1, 10), strict=True)
    yield f"If the two lexical exclusions could change with every read, the corresponding 10% bound at 524,288 would be {relaxed:,} of {n:,} older pages. This counts a page only while it remains in the linear bank. An exact fetch can retrieve a page outside this bound."
    yield ""
    yield "## Small exact example"
    yield ""
    bank = [signs([100, 1, 1])] + [signs([1, 1, 1])] * 8
    single = envelope(bank, paired=False)[0]
    pair = envelope(bank)[0]
    yield f"One page has exponentials (100, 1, 1). Eight others use (1, 1, 1). The arbitrary-feature upper bound on the first page is {single} ({float(single):.2%}). The exact supremum for a paired softmax with unconstrained logits is {pair} ({float(pair):.2%}). Only the looser relaxation allows a quarter of the mass. Repeating every token 16 times within its page leaves both ratios unchanged."
    yield ""
    yield "The calculation assumes one unchanged write matrix per KV head. A different prefix, a changed writer, an exact page lookup and a signed correction in hidden space each require separate analysis."


if __name__ == "__main__":
    print("\n".join(render()))
