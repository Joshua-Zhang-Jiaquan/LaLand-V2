"""Single-view ancestral sampling for the same marginal suffix distribution.

The sampler is separate from scoring and only supports a fresh suffix. The
callback owns an exact, unmodified ancestral sampler for the chosen reader.
"""

from operator import index

HORIZON = 256
SHORT_PREFIX = 4096 - HORIZON
SPANS = (16384, 65536, 131072, 262144, 524288)


def work(span):
    """Input and output token counts. Runtime and the attention cost are not modeled."""
    if type(span) is not int or span not in SPANS:
        raise ValueError("unregistered full context length")
    size = span - HORIZON
    return {
        "short_prefix": SHORT_PREFIX,
        "long_prefix": size,
        "dual_prefix": SHORT_PREFIX + size,
        "dual_output_positions": 2 * HORIZON,
        "expected_sampled_prefix": (SHORT_PREFIX + size) // 2,
        "sampled_output_positions": HORIZON,
    }


def ancestral(prefix, sample, rng):
    """Draw one suffix without materializing the other view.

    prefix is the complete history ending just before one scored episode.
    sample(history, count, rng) must use the same frozen model and its native
    next-token probabilities. It receives only the selected context. Do not
    use for forced continuations, posterior conditioning or mixture-greedy
    decoding. Return token IDs without exposing a routing label as output.
    """
    lengths = work(len(prefix) + HORIZON)
    bit = rng.getrandbits(1)
    if type(bit) is not int or bit not in (0, 1):
        raise ValueError("expected one random bit")
    history = prefix if bit else prefix[-lengths["short_prefix"] :]
    out = tuple(sample(history, HORIZON, rng))
    if len(out) != HORIZON:
        raise ValueError("expected a complete fixed-length sample")
    if any(isinstance(v, bool) or index(v) < 0 for v in out):
        raise ValueError("expected nonnegative token IDs")
    return out
