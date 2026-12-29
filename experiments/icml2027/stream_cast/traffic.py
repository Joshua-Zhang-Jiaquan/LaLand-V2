"""Analytic data volume for one vocabulary conversion per non-empty projection."""

import json


VOCAB = 248_070
CHUNK = 256


def row(active, width, chunk=CHUNK, vocab=VOCAB):
    if (
        not active
        or any(type(x) is not int or x < 0 for x in active)
        or any(type(x) is not int or x <= 0 for x in (width, chunk, vocab))
    ):
        raise ValueError("invalid vocabulary, segment count or chunk")
    calls = sum(max(1, (n + chunk - 1) // chunk) for n in active)
    full = sum((n + chunk - 1) // chunk for n in active)
    elements = width * vocab
    # Count only nonempty forward projections for saved traffic. Disregard recomputations.
    return dict(
        targets=sum(active),
        segments=len(active),
        calls=calls,
        nonempty=full,
        proposed_casts=1,
        retained_bytes=2 * elements,
        logical_conversion_bytes_saved=(full - 1) * 6 * elements,
    )


# Separate from the streamed 16K calibration row. Exclude the 15,936 alignment step.
LONG = ((65536, 2048, 16), (131072, 512, 16), (262144, 256, 16), (524288, 128, 16))


def schedule(width, active):
    rows = sum(s * b for _, s, b in LONG)
    pieces = [(row([active] * (n // 4096), width), s * b * 3 // 4) for n, s, b in LONG]
    return dict(
        total_rows=rows,
        positions=sum(n * s * b for n, s, b in LONG),
        plain_rows=sum(m for _, m in pieces),
        nominal_ordinary_casts=sum(r["nonempty"] * m for r, m in pieces),
        proposed_ordinary_casts=sum(r["proposed_casts"] * m for r, m in pieces),
        logical_conversion_bytes_saved=sum(
            r["logical_conversion_bytes_saved"] * m for r, m in pieces
        ),
    )


def scenarios():
    return {
        str(d): {
            str(n): {
                decoder: row([active] * (n // 4096), d)
                for decoder, active in (("diffusion_example", 2560), ("ar", 4096))
            }
            for n in (16384, 65536, 131072, 262144, 524288)
        }
        for d in (256, 512)
    }


if __name__ == "__main__":
    result = dict(
        row=scenarios(),
        ordinary_long_stages={
            str(w): {
                label: schedule(w, active)
                for label, active in (("ar", 4096), ("diffusion_example", 2560))
            }
            for w in (256, 512)
        },
    )
    print(json.dumps(result, sort_keys=True, indent=2))
