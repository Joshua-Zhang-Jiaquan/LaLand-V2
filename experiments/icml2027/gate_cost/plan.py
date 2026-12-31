"""Pure Python inputs, balanced trial design, static accounting and paired intervals."""

from itertools import permutations
from random import Random
from statistics import median


MODES = ("lexical", "contiguous", "cued")
WORKLOADS = ("train_chunk", "read_256")
LENGTHS = (16384, 65536)
SEED = 42
DRAWS = 10000
INDEX_BYTES = 2 * (1 << 18) * 3 * 4
ORDERINGS = tuple(permutations(MODES))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def _repeats(repeats):
    check(
        type(repeats) is int and repeats > 0 and repeats % 6 == 0,
        "use a positive multiple of six paired repeats",
    )


def validate(length, documents, repeats):
    check(type(length) is int and length in LENGTHS, "expected 16384 or 65536 tokens")
    check(type(documents) is int and documents >= 2, "need multiple documents")
    _repeats(repeats)


def orders(document, workload, repeats):
    """Every method takes each position twice per block of six rounds."""
    check(type(document) is int and document >= 0, "unexpected document number")
    _repeats(repeats)
    rng = Random(SEED + 2 * document + WORKLOADS.index(workload))
    result = []
    for _ in range(repeats // 6):
        result.extend(rng.sample(ORDERINGS, len(ORDERINGS)))
    return result


def generated(length, document):
    """Draw a mixed-repetition document and insert eight controlled suffix cuts.

    Each of the final eight visible pages has its own reserved key. The
    background cannot duplicate it. Both local and distant candidates,
    short and long matches, recency fallback and missing continuations
    are exercised. No key occurs in any other injected query.
    """
    check(type(length) is int and length in LENGTHS, "unsupported generated length")
    check(type(document) is int and document >= 0, "unexpected document number")
    rng = Random(0x470000 + SEED + document)
    x = [rng.randrange(512 if (i // 256) % 3 == 0 else 200000) for i in range(length)]
    pages = length // 16
    expected = {m: [] for m in MODES}

    def put(page, values, offset=0):
        start = 16 * page + offset
        x[start : start + len(values)] = values

    for j in range(8):
        pos = pages - 16 + 2 * j
        recent = pos - 2
        distant, local = 8 + 4 * j, pages - 64 + j
        key = list(range(240000 + 16 * j, 240016 + 16 * j))
        put(pos - 1, key)
        native = (distant, recent)
        cropped = (recent, recent - 1)
        if j == 0:
            put(local, key[:10])
            native = cropped = (local, recent)
        elif j == 1:
            put(distant, key[-4:], 11)
        elif j == 2:
            put(distant, key[3:11], 7)
        elif j == 3:
            put(distant, key[8:])
        elif j == 4:
            put(distant, key[:7], 1)
        elif j == 5:
            put(distant, key[:8], 8)
        elif j == 6:
            put(local, key[4:])
            put(distant, key[:8])
            native, cropped = (local, distant), (local, recent)
        else:
            put(distant, key[:11])
            put(distant + 1, key[-4:], 11)
            native = (distant, distant + 1)
        expected["lexical"].append(native)
        expected["contiguous"].append(cropped if j in (2, 4, 5, 6) else native)
        expected["cued"].append(cropped if j in (4, 5) else native)
    return x, expected


def archive_counts(length):
    """Model Pages.append after 4096-token prefill segments and 32-token commits."""
    check(length in LENGTHS, "unsupported request length")
    chunks = []

    def append(n):
        while chunks and chunks[-1].bit_length() <= n.bit_length():
            n += chunks.pop()
        chunks.append(n)

    for offset in range(0, length - 256, 4096):
        append(min(4096, length - 256 - offset) // 16)
    counts = []
    for _ in range(8):
        counts.append(len(chunks))
        append(2)
    return counts


def static_cost(length, workload, mode):
    """Expected diagnostic totals and named logical tensor sizes for one document."""
    check(length in LENGTHS and workload in WORKLOADS and mode in MODES, "unknown selector case")
    full = workload == "train_chunk"
    calls = 1 if full else 8
    queries = length // 32 if full else 8
    width = queries if full else 1
    active = queries - 128 if full else queries
    gate = 0 if mode == "lexical" else active
    chunks = [1] if full else archive_counts(length)
    chunks_per_query = queries if full else sum(chunks)
    writes = 31 * (length // 16) if full else 0
    mask = {"lexical": 0, "contiguous": 96, "cued": 480}[mode]
    long = mode == "cued"
    meter = dict(
        sorted_events=writes,
        prior_posting_reads=0 if full else queries * 62,
        index_snapshot_bytes=INDEX_BYTES if full else 0,
        posting_write_offers=3 * writes,
        posting_probes=queries * 62,
        token_comparisons=queries * 62 * 16**2,
        adjacent_pair_checks=queries * 62 * 15**2,
        archive_gather_bytes=chunks_per_query * 63 * 16 * 4,
        gate_queries=gate,
        gate_rank_slots=gate * 62,
        gate_address_checks=gate * 124,
        gate_cached_id_slots=gate * 2,
        gate_token_comparisons=gate * mask,
        gate_pair_checks=gate * 420 if long else 0,
        gate_four_checks=gate * 312 if long else 0,
        gate_eight_checks=gate * 144 if long else 0,
    )
    lanes = min(gate, width)
    sizes = dict(
        index_per_state=INDEX_BYTES,
        prebuilt_indices=0 if full else 8 * INDEX_BYTES,
        largest_logical_id_archive=4 * (length if full else length - 32),
        ranking_per_call=width * 62 * 8,
        gathered_candidates_per_call=width * 62 * 16 * 4,
        native_token_equality_per_call=width * 62 * 16**2,
        cached_pair_rows_per_call=lanes * 2 * 16 * 4,
        gate_match_masks_per_call=lanes * (mask + (420 + 312 + 144 if long else 0)),
    )
    return dict(
        calls=calls,
        queries=queries,
        archive_chunks=chunks,
        native_per_query=dict(
            posting_probes=62,
            token_comparisons=62 * 16**2,
            adjacent_pair_checks=62 * 15**2,
            archive_gather_bytes_per_chunk=63 * 16 * 4,
        ),
        extra_per_positive_cutoff_query={
            k: v // active for k, v in meter.items() if k.startswith("gate_")
        },
        meter=meter,
        logical_tensor_bytes=sizes,
    )


def _interval(values, draws):
    samples = sorted(median(values[i] for i in row) for row in draws)
    return dict(
        estimate=median(values), ci95=[samples[DRAWS // 40 - 1], samples[39 * DRAWS // 40 - 1]]
    )


def summarize(samples):
    """Use paired per-round differences and ratios, then median within and across documents."""
    check(len(samples) >= 2, "need multiple paired documents")
    _repeats(len(samples[0]))
    clocks = ("wall_ns", "process_ns")
    check(
        all(len(doc) == len(samples[0]) for doc in samples)
        and all(
            set(trial) == set(MODES)
            and all(
                set(entry) == set(clocks) and all(type(v) is int and v > 0 for v in entry.values())
                for entry in trial.values()
            )
            for doc in samples
            for trial in doc
        ),
        "invalid paired observations",
    )
    rng = Random(SEED)
    draws = [rng.choices(range(len(samples)), k=len(samples)) for _ in range(DRAWS)]
    result = {}
    for clock in clocks:

        def paired(metric):
            return _interval([median(metric(row) for row in doc) for doc in samples], draws)

        contrasts = {}
        for i, new in enumerate(MODES):
            for old in MODES[:i]:
                contrasts[new + "_vs_" + old] = dict(
                    ratio=paired(lambda row: row[new][clock] / row[old][clock]),
                    delta_ns=paired(lambda row: row[new][clock] - row[old][clock]),
                )
        result[clock] = dict(
            latency_ns={m: paired(lambda row: row[m][clock]) for m in MODES},
            paired=contrasts,
        )
    return result
