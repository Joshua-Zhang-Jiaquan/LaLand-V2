"""Shape arithmetic only. All values refer to one rank and one sequential request."""

from collections import Counter
from dataclasses import dataclass, field

WIDTHS = (16384, 65536, 131072, 262144, 524288)


@dataclass
class Forest:
    """Shape-only simulation of binary concatenation including a nonuniform final append."""

    parts: list = field(default_factory=list)
    pages: int = 0
    merged: int = 0
    peak_chunks: int = 0

    def push(self, n):
        self.pages += n
        while self.parts and self.parts[-1].bit_length() <= n.bit_length():
            n += self.parts.pop()
            self.merged += n
        self.parts.append(n)
        self.peak_chunks = max(self.peak_chunks, len(self.parts))


def schedule(prompt, suffix, mode):
    """Emit (kind, tokens, repeat). Repeated strict reads have the same committed prefix."""
    for start in range(0, prompt, 4096):
        yield "prefill", min(4096, prompt - start), 1
    for i in range(0, suffix, 32):
        if mode == "generate":
            yield "read", 32, 1
            yield "write", 32, 1
        else:
            yield "read", 32, 32 if mode == "strict" else 1
            # The last target is scored but never needs committing.
            if i + 32 < suffix:
                yield "prefill", 32, 1


def account(c, prompt, suffix=0, mode="generate", batch=1):
    """BF16, cache-disabled, greedy, aligned requests. Fully materialized FP32 weights."""
    if (
        not all(type(x) is int for x in (prompt, suffix, batch))
        or min(prompt, suffix) < 0
        or batch < 1
        or prompt % 32
        or suffix % 32
        or not 0 < prompt + suffix <= c.max_seq
        or mode not in ("generate", "strict", "shared")
        or c.correction == "evicted"
        or c.retrieval not in ("lexical", "indexed", "exhaustive")
        or c.archive != "device"
    ):
        raise ValueError("unsupported aligned request")
    d, v, e, r = c.d_model, c.kv_heads * c.dh, c.embed_width, c.router_dim
    state = 2 * v * (c.dh + 1)
    query = 2 * d * (c.dh + 1)
    lexical = c.retrieval == "lexical"
    indexed = c.retrieval == "indexed"
    persistent = c.location == "persistent"
    gates = int(c.memory in ("gated", "write")) + int(c.memory in ("gated", "forget"))
    index = 2 * 262144 * 3 * 4 if lexical else (4 * 4096 * 17 * 4 if indexed else 0)
    history = 8 * 2 * v if gates else 0
    kv = 2 * 16 * v * 2
    route = 0 if lexical else 4 * r
    raw = 4 * 16 if lexical or c.copy_dim else 0
    payload = kv + route + history + raw
    forest = Forest()
    a = Counter(
        commits=0,
        committed_tokens=0,
        plan_calls=0,
        plan_blocks=0,
        read_calls=0,
        gated_blocks=0,
        max_write_pages=0,
        max_plan_blocks=0,
    )
    for kind, n, repeat in schedule(prompt, suffix, mode):
        reading = kind == "read"
        if not reading:
            forest.push(n // 16)
            a["commits"] += 1
            a["committed_tokens"] += n
            a["max_write_pages"] = max(a["max_write_pages"], n // 16)
        if not reading and not (persistent and kind == "prefill"):
            continue
        calls = repeat
        blocks = n // 32 * calls
        a["plan_calls"] += calls
        a["plan_blocks"] += blocks
        a["max_plan_blocks"] = max(a["max_plan_blocks"], n // 32)
        if reading:
            a["read_calls"] += calls
        # The first read without a prefix has a single FP32 sentinel K/V chunk.
        chunks = len(forest.parts)
        visits = chunks * blocks
        a["kv_gather_bytes"] += 3 * kv * (visits if chunks else 2 * blocks)
        a["pointer_gather_bytes"] += 2 * raw * visits * bool(c.copy_dim and reading)
        if c.correction == "surviving" and gates:
            a["factor_gather_bytes"] += 2 * history * visits
            if chunks:
                a["gated_blocks"] += blocks
        if lexical:
            a["id_gather_bytes"] += 63 * raw * visits
            a["lexical_candidate_slots"] += 62 * blocks * bool(chunks)
        elif indexed:
            a["hash_gather_bytes"] += 64 * route * max(visits, blocks)
            a["fine_dots"] += 64 * blocks
        else:
            a["coarse_dots"] += blocks * (forest.pages // 8)
            # Pool each region once per call, then reuse it across that call's queries.
            a["pool_input_bytes"] += calls * (forest.pages // 8) * 8 * route
            a["dense_concat_bytes"] += calls * forest.pages * route * (chunks > 1)
            a["fine_dots"] += 40 * blocks

    for key in (
        "kv_gather_bytes",
        "pointer_gather_bytes",
        "factor_gather_bytes",
        "id_gather_bytes",
        "hash_gather_bytes",
        "coarse_dots",
        "pool_input_bytes",
        "dense_concat_bytes",
        "fine_dots",
        "lexical_candidate_slots",
    ):
        a[key] *= batch
    a["chunk_gather_bytes"] = sum(
        a[k + "_gather_bytes"] for k in ("kv", "pointer", "factor", "id", "hash")
    )
    a["fine_gather_bytes"] = a["fine_dots"] * route if c.retrieval == "exhaustive" else 0
    a["token_comparisons"] = a["lexical_candidate_slots"] * 256
    a["pair_checks"] = a["lexical_candidate_slots"] * 225
    a["peak_chunks"] = forest.peak_chunks
    a["archive_merge_bytes"] = batch * forest.merged * payload
    a["archive_payload_bytes"] = batch * forest.pages * payload
    a["kv_payload_bytes"] = batch * forest.pages * kv
    a["factor_payload_bytes"] = batch * forest.pages * history
    a["index_bytes"] = batch * index * bool(forest.pages)
    a["index_snapshot_bytes"] = a["commits"] * batch * index
    a["lexical_clone_bytes"] = max(a["commits"] - 1, 0) * batch * index * lexical
    a["lexical_sorted_events"] = batch * forest.pages * 31 * lexical
    a["max_shared_write_matrix_bytes"] = batch * a["max_write_pages"] * state * 4
    a["max_plan_matrix_bytes"] = batch * a["max_plan_blocks"] * state * 4

    h, l = c.encoder_layers, c.denoiser_layers
    enc = h if c.hierarchy else 0
    body = l + (h - enc)
    latent = c.latent_width or max(2, min(256, d // 8 * 2))
    a["carry_bytes"] = (
        a["archive_payload_bytes"]
        + a["index_bytes"]
        + batch
        * bool(forest.pages)
        * (4 * (enc + 2) * state + history + 2 * d + persistent * 4 * latent)
    )
    passes = 4 if c.decoder == "diffusion" else 32
    a["decoder_passes"] = suffix // 32 * passes if mode == "generate" else suffix
    a["output_calls"] = a["decoder_passes"] + (suffix // 32 if mode == "generate" else 0)
    a["table_casts"] = a["output_calls"]
    a["logit_rows"] = batch * (suffix + (suffix // 32 if mode == "generate" else 0))
    a["logit_fp32_bytes"] = a["logit_rows"] * c.text_vocab * 4
    a["vocab_macs"] = a["logit_rows"] * (d + c.text_vocab) * e
    written = batch * a["committed_tokens"]
    queries = batch * a["plan_blocks"] * 32
    decoded = batch * a["decoder_passes"] * 32
    pages = written // 16
    forget = c.memory in ("gated", "forget")
    write = c.memory in ("gated", "write")
    a["gate_projection_macs"] = pages * gates * d * 2 * v
    a["shared_write_macs"] = written * state
    a["write_gate_multiplications"] = pages * state * write
    # Logical values of the matrix-shaped explicit operations in memory.advance.
    # A tiled cumulative reduction is backend-dependent, so count its lanes separately.
    a["forget_divisions"] = pages * state * forget
    a["forget_additions"] = pages * state * forget
    a["forget_multiplications"] = pages * state * forget
    a["old_transport_multiplications"] = pages // 2 * state * forget
    a["factor_fp64_logs"] = pages * 2 * v * gates
    a["shared_cumsum_lanes"] = (pages + (0 if forget else batch * a["commits"])) * state
    a["encoder_write_macs"] = written * enc * state
    a["encoder_linear_macs"] = written * enc * query
    a["encoder_exact_macs"] = written * enc * 2 * d * 32
    a["plan_linear_macs"] = queries * query
    a["decoder_linear_macs"] = decoded * body * query
    a["decoder_exact_macs"] = decoded * body * 2 * d * 80
    remove = {"surviving": 32, "subtract": 48, "uncorrected": 0}[c.correction]
    a["correction_macs"] = batch * a["plan_blocks"] * state * remove
    a["correction_subtractions"] = batch * a["plan_blocks"] * state * bool(remove)
    a["factor_multiplies"] = batch * a["gated_blocks"] * state * 2
    a["factor_reduction_adds"] = batch * a["gated_blocks"] * state
    a["factor_fp64_exp"] = batch * a["gated_blocks"] * 2 * 2 * v

    # Counts are per operator invocation. A wider aligned batch shares each conversion.
    def layer(ffn):
        return d * (2 * d + 2 * v + 3 * ffn)

    a["encoder_cast_values"] = a["commits"] * (
        e * d + enc * layer(c.ffn) + 2 * d * v + gates * 2 * v * (d + 1) + (0 if lexical else d * r)
    )
    a["plan_cast_values"] = (
        a["plan_calls"] * (2 * d * d + (0 if lexical else d * r)) + a["read_calls"] * v * c.copy_dim
    )
    a["body_cast_values"] = a["decoder_passes"] * (
        e * d + l * layer(c.body_ffn) + (h - enc) * layer(c.ffn)
    )
    a["refiner_cast_values"] = 0
    if c.refinement != "none":
        cell = 11 * latent**2 + (2 * latent if c.refinement == "diffusion" else 0)
        a["refiner_cast_values"] = a["plan_calls"] * ((2 * d + v) * latent + c.rounds * cell)
        # Persistent read-only advance and completed clean write both invoke commit_clean.
        a["refiner_cast_values"] += persistent * (a["commits"] + a["read_calls"]) * d * latent
    output = e * (d + c.text_vocab)
    a["output_cast_values"] = a["output_calls"] * output
    a["pointer_cast_values"] = a["output_calls"] * (d * c.copy_dim + d + 1) * bool(c.copy_dim)
    a["weight_cast_values"] = sum(
        a[k + "_cast_values"] for k in ("encoder", "plan", "body", "refiner", "output", "pointer")
    )
    a["bf16_cast_output_bytes"] = 2 * a["weight_cast_values"]
    a["projection_cache_bytes"] = 2 * output * bool(a["output_calls"])
    a["avoided_bf16_cast_bytes"] = 2 * a["output_cast_values"] - a["projection_cache_bytes"]
    return dict(a)


def archive_trial(width, segment, *, batch=1, prior=0, heads=2, dim=64):
    """Original Pages path, one forward and one gradient accumulation. Excludes replay."""
    if (
        not 0 <= prior < width
        or min(segment, batch, heads, dim) < 1
        or prior % 32
        or segment % 32
        or (width - prior) % segment
    ):
        raise ValueError("unaligned archive")
    forest = Forest([prior // 16], prior // 16) if prior else Forest()
    page = batch * 2 * heads * 16 * dim * 2
    outputs = gathered = gradient_zeros = 0
    for _ in range(prior, width, segment):
        forest.push(segment // 16)
        physical = segment // 32 * 3 * page
        outputs += physical
        gathered += physical * len(forest.parts)
        gradient_zeros += page * forest.pages
    return dict(
        original_gather_bytes=gathered,
        original_merge_bytes=page * forest.merged,
        original_backward_zero_bytes=gradient_zeros,
        output_bytes=outputs,
        input_gradient_bytes=page * forest.pages,
    )


def branch_budget(c, width, p):
    """One five-way synthetic long_context trial, with one generated block per arm.

    The branch iterator holds references to the common, shared, original, changed,
    absent and yielded prefix states at the first yield. Count that simultaneous
    logical payload, deduplicating aliases. Excludes transient or prior decoder states.
    """
    if (
        type(width) is not int
        or type(p) is not int
        or width % 4096
        or width > c.max_seq
        or not 16 <= p < width - 192
        or p % 16
    ):
        raise ValueError("choose a synthetic placement in a complete 4096-token grid")
    prompt = width - 32
    later = p + 16 * ((width - 40 - p) // 32)
    a = p // 4096 * 4096
    b = later // 4096 * 4096
    z = (prompt - 8) // 4096 * 4096
    total = account(c, prompt, 32)
    keys = (
        "committed_tokens",
        "commits",
        "plan_calls",
        "plan_blocks",
        "table_casts",
        "archive_merge_bytes",
        "chunk_gather_bytes",
        "index_snapshot_bytes",
        "bf16_cast_output_bytes",
        "correction_macs",
    )
    # The shared tree avoids exactly two full prefixes up to z, one up to b, one up to a.
    cumulative = Counter({k: 5 * total[k] for k in keys})
    for cut in (z, z, b, a):
        if cut:
            prefix = account(c, cut)
            for k in keys:
                cumulative[k] -= prefix[k]

    def advance(lo, hi, state):
        if lo == hi:
            return state
        parts = [] if state is None else list(state)
        for start in range(lo, hi, 4096):
            n = min(4096, hi - start) // 16
            while parts and parts[-1][1].bit_length() <= n.bit_length():
                n += parts.pop()[1]
            parts.append((object(), n))
        return tuple(parts)

    common = advance(0, a, None)
    shared = advance(a, b, common)
    original = advance(b, z, shared)
    changed = advance(b, z, shared)
    absent = advance(a, z, common)
    yielded = advance(z, prompt, original)
    states = [s for s in (common, shared, original, changed, absent, yielded) if s]
    pages = sum(dict(chunk for s in states for chunk in s).values())
    count = len({id(s) for s in states})
    per_page = total["archive_payload_bytes"] // (width // 16)
    fixed = total["carry_bytes"] - total["archive_payload_bytes"]
    return dict(
        cumulative,
        first_yield_states=count,
        first_yield_unique_pages=pages,
        first_yield_carry_bytes=count * fixed + pages * per_page,
    )
