"""Persistent tensor inventory and independent interval arithmetic for cost estimates."""

import json
from itertools import accumulate
from random import Random


def nodes(prefix):
    """All reachable completed nodes, without traversing the old append snapshots."""
    stack = list(prefix.roots)
    while stack:
        node = stack.pop()
        yield node
        stack.extend(node.children)


def inventory(prefix):
    """Actual live tensor storage by pointer, excluding autograd and Python metadata."""
    raw = []
    summaries = []
    root_list = tuple(nodes(prefix))
    for node in root_list:
        summaries.extend(t for t in node.summary if t is not None)
        raw.extend(node.parts)
    raw.extend(prefix.tail)
    kv = [t for part in raw for t in part[:2]]
    gates = [t for part in raw for t in part[2:]]

    def logical(group):
        return sum(t.numel() * t.element_size() for t in group)

    def allocated(group):
        stores = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in group}
        return sum(stores.values())

    return dict(
        pages=prefix.size,
        nodes=len(root_list),
        leaves=prefix.size // prefix.chunk,
        roots=len(prefix.roots),
        raw_parts=len(raw),
        kv_bytes=logical(kv),
        gate_bytes=logical(gates),
        summary_bytes=logical(summaries),
        raw_storage_bytes=allocated(kv + gates),
        summary_storage_bytes=allocated(summaries),
    )


def interval_count(left, right):
    """Number of dyadic summaries, by consuming odd endpoints bottom up."""
    if not 0 <= left <= right:
        raise ValueError("expected nonnegative ordered bounds")
    count = 0
    while left < right:
        count += (left & 1) + (right & 1)
        left = (left + 1) // 2
        right //= 2
    return count


def schedule(pages, chunk, local):
    """Count touched chunks arithmetically, independently of Prefix.read."""
    if min(pages, chunk) < 1:
        raise ValueError("positive capacity and chunk width required")
    rng = Random(44117)
    visits = [0] * (pages + 1)
    queries = kept = exact_count = partials = summaries = visible = maximum = 0
    for p in range(0, pages, 2):
        queries += 1
        n = max(0, min(2, p - 1))
        exact = [p - 1] if p else []
        if n:
            exact += [p - 2 - i for i in range(n)] if local else rng.sample(range(p - 1), n)
        exact_count += len(exact)
        full, tail = divmod(p, chunk)
        touched = sorted({i // chunk for i in exact if i // chunk < full})
        start = 0
        for limit in (*touched, full):
            summaries += interval_count(start, limit)
            start = limit + 1
        if tail:
            touched.append(full)
        partials += len(touched)
        n = 0
        for i in touched:
            a = i * chunk
            b = min(a + chunk, p)
            visits[a] += 1
            visits[b] -= 1
            n += b - a
        for i in exact:
            visits[i] -= 1
            visits[i + 1] += 1
        visible += n
        kept += n - len(exact)
        maximum = max(maximum, n - len(exact))
    loads = list(accumulate(visits))
    assert sum(loads) == kept and min(loads) == 0
    return dict(
        queries=queries,
        summaries=summaries,
        partials=partials,
        visible_local_pages=visible,
        contracted_local_pages=kept,
        exact_pages=exact_count,
        max_contracted_per_query=maximum,
        unique_recontracted_pages=sum(v > 0 for v in loads),
        max_repetitions_of_one_page=max(loads),
    )


def profile(pages, chunk, heads, dim, gated, trace):
    """One stream, aligned cuts and one raw piece per complete chunk."""
    leaves = pages // chunk
    completed = leaves * chunk
    count = 2 * leaves - leaves.bit_count()
    full = 1 + 2 * pages - pages.bit_count()
    g = heads * 2 * dim
    m = g * (dim + 1)
    kv_page = 2 * 2 * heads * 16 * dim
    factors = 2 * g * 4 if gated else 0
    payload = (m + g * gated) * 4
    raw_pages = trace["contracted_local_pages"]
    references = trace["partials"] * (2 + 2 * gated) + trace["summaries"] * (1 + gated)
    return dict(
        kv_bytes=pages * kv_page,
        gate_bytes=pages * factors,
        completed_nodes=count,
        summary_bytes=count * payload,
        full_tree_bytes=full * payload,
        raw_and_summaries_bytes=pages * (kv_page + factors) + count * payload,
        state_outputs_bytes=trace["queries"] * m * 4,
        exact_outputs_bytes=trace["queries"] * 3 * kv_page,
        kv_projection_pages=completed + raw_pages,
        kv_projection_ratio=(completed + raw_pages) / pages,
        kv_projection_flops=(completed + raw_pages) * 32 * m,
        local_projection_kv_bytes=raw_pages * kv_page,
        summary_input_bytes=trace["summaries"] * payload,
        query_tensor_references=references,
    )


def profiles():
    rows = []
    for positions in (16384, 65536, 131072, 262144, 524288):
        pages = positions // 16
        for chunk in (4, 8, 16, 32):
            for local in (False, True):
                trace = schedule(pages, chunk, local)
                rows.append(
                    dict(
                        positions=positions,
                        chunk=chunk,
                        route="nearest" if local else "uniform",
                        trace=trace,
                        additive=profile(pages, chunk, 2, 64, False, trace),
                        gated=profile(pages, chunk, 2, 64, True, trace),
                    )
                )
    return dict(heads=2, width=64, seed=44117, rows=rows)


if __name__ == "__main__":
    print(json.dumps(profiles(), indent=2, sort_keys=True, allow_nan=False))
