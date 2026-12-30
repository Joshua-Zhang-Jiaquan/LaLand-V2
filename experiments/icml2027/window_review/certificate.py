"""Source-bound integer audit of S35. Reads only the listed Python sources."""

import hashlib
import json
from pathlib import Path

FILES = (
    "hl-block200/data.py",
    "hl-block200/evaluate.py",
    "hl-block200/model.py",
    "icml2027/architecture/decoder.py",
    "icml2027/architecture/vocabulary.py",
    "icml2027/campaign/matrix.py",
    "icml2027/controls/__init__.py",
    "icml2027/controls/attention.py",
    "icml2027/controls/config.py",
    "icml2027/controls/network.py",
    "icml2027/evaluation/controls.py",
    "icml2027/evaluation/development.py",
    "icml2027/evaluation/inference.py",
    "icml2027/evaluation/long_context.py",
    "icml2027/training/objective.py",
    "icml2027/training/train.py",
)
PIN = "ac1dc6bf320011a02d72f5b65872c47fa7658376cb8c9282a06e3b4126f43e26"
WINDOW, TILE, LAYERS, HEADS, KV = 1024, 128, 28, 10, 2
CAPS = (16384, 65536, 131072, 262144, 524288)
WIDTH = WINDOW + TILE - 1
REACH = 1 + LAYERS * (WINDOW - 1)
FORWARD = tuple(((1 << WINDOW) - 1) << i for i in range(TILE))


def check(value, message):
    if not value:
        raise ValueError(message)


def source(root):
    lines = (f"{hashlib.sha256((root / f).read_bytes()).hexdigest()}  {f}\n" for f in FILES)
    check(hashlib.sha256("".join(lines).encode()).hexdigest() == PIN, "review changed S35 sources")


def _row(query, origin, bits):
    """An independent inclusive-window oracle in absolute clean-token coordinates."""
    first = max(0, query + 1 - WINDOW)
    check(origin <= first, "missing history")
    expected = ((1 << (query + 1 - first)) - 1) << (first - origin)
    check(bits == expected, "lost past, future read or padding leak")


def append(batch, offset, n):
    """Exhaust live rows and packed tile indices without constructing a dense attention map."""
    check(batch > 0 and offset >= 0 and n > 0, "bad append")
    past = min(WINDOW - 1, offset)
    length = past + n
    if length <= WINDOW:
        for j in range(n):
            # Equal length uses the triangle. A single query sees all supplied keys.
            # Multi-query cached appends use the lower-right triangle.
            last = j if past == 0 else length - 1 if n == 1 else length - n + j
            _row(offset + j, offset - past, (1 << (last + 1)) - 1)
        return 1

    pad, tail = WINDOW - 1 - past, (-n) % TILE
    tiles = 1 + (length + pad + tail - WIDTH) // TILE
    check(tiles * TILE == n + tail, "wrong unfolded length")
    group = max(1, (1 << 24) // (batch * HEADS * TILE * WIDTH))
    calls = 0
    for start in range(0, tiles, group):
        count = min(tiles - start, group)
        calls += 1
        for flat in range(batch * count):
            # Transpose B,H,G to B,G,H then flatten B,G. The mask expands on B.
            b, local = divmod(flat, count)
            t = start + local
            output = (flat // count) * tiles + start + flat % count
            check(divmod(output, tiles) == (b, t), "wrong output row")
            check(t == start + flat % count and b < batch, "wrong mask group")
        for t in range(start, start + count):
            shift = t * TILE
            origin = offset - past + shift - pad
            live = ~((1 << max(0, pad - shift)) - 1)
            for i in range(min(TILE, n - shift)):
                # The band is shared by all batches and heads. The tail is sliced off.
                _row(offset + shift + i, origin, FORWARD[i] & live)
    return calls


def walk(batch, chunks):
    offset = calls = 0
    for n in chunks:
        calls += append(batch, offset, n)
        offset += n
    return dict(batch=batch, tokens_per_row=offset, appends=len(chunks), calls_per_layer=calls)


def gaps(n):
    """Only geometry. No documents, probes, random seeds or target tokens are accessed."""
    # First generated token at n-32. Last changed ID at p+11. Gap is n-40-(p+12).
    maximum = REACH - 9
    slots = n // (256 if n == 524288 else 128) - 3
    # Compute all twenty development placements with integer arithmetic.
    distances = [n - 52 - 128 * ((2 * (j % 10) + 1) * slots // 20) for j in range(20)]
    bound = sum(g <= maximum for g in distances)
    counts = [0] * 10
    visible = [0] * 10
    for p in range(16, n - 192, 16):
        gap = n - 52 - p
        depth = (10 * gap) // n
        counts[depth] += 1
        visible[depth] += gap <= maximum
    check(all(counts), "empty depth bin")
    return dict(
        development_net_ceiling_per_language=bound,
        development_two_hit_gate_impossible=bound < 2,
        unreachable_depth_bins=[i for i, k in enumerate(visible) if not k],
        mixed_depth_bins=[i for i, k in enumerate(visible) if 0 < k < counts[i]],
        earliest_input_for_any_suffix_logit=max(0, n - 256 - REACH),
    )


def certificate():
    source(Path(__file__).resolve().parents[2])
    return dict(
        source_sha256=PIN,
        screen="S35",
        scope="geometry_only",
        layers=LAYERS,
        window=WINDOW,
        tile=TILE,
        query_heads=HEADS,
        kv_heads=KV,
        max_hidden_distance=REACH - 1,
        max_previous_ids=REACH,
        last_reachable_gap=REACH - 9,
        whole_binding_reachable_through_gap=REACH - 20,
        checks=dict(
            packed=walk(4, (16384,)),
            regrouped=walk(1, (4096,) * 4),
            short_suffix=walk(2, (3840, 256)),
            full_suffix=walk(2, (4096, 4096, 4096, 3840, 256)),
            probe_prefix=walk(1, (4096, 4096, 4096, 4064)),
            greedy_prefix_calls=[append(1, 16352, i) for i in (1, 2, 3)],
            irregular=walk(3, (1, 127, 128, 129, 638, 1, 2, 1153)),
        ),
        spans={str(n): gaps(n) for n in CAPS},
    )


if __name__ == "__main__":
    print(json.dumps(certificate(), sort_keys=True, indent=2))
