"""Shape arithmetic only. No long page matrix or model allocation."""

import json
from random import Random

from .plan import layout, row_path


def exact_pages(p, local, rng):
    if not p:
        return [-1, -1, -1]
    n = min(2, p - 1)
    pair = list(range(p - 2, p - 2 - n, -1)) if local else rng.sample(range(p - 1), n)
    return [p - 1, *pair, *([-1] * (2 - n))]


def schedule(pages, local, gated, tile=8):
    table = layout(1, pages)
    rng = Random(44117)
    runs = []
    for p in range(0, pages, 2):
        ids = exact_pages(p, local, rng)
        runs.append(len(row_path(table, 0, p, ids, gated)))
    lanes = 0
    for start in range(0, len(runs), tile):
        group = runs[start : start + tile]
        lanes += max(group) * len(group)
    return dict(
        queries=len(runs),
        nodes=table.nodes,
        valid=sum(runs),
        padded=lanes,
        longest=max(runs),
        tile=tile,
    )


def project(pages, heads, dim, policy, trace):
    """One row of operators, counting repeated queries and work on inactive lanes."""
    f = policy in ("forget", "gated")
    w = policy in ("write", "gated")
    nodes = trace["nodes"]
    parents = nodes - 1 - pages
    m = heads * 2 * dim * (dim + 1)
    g = heads * 2 * dim
    v = trace["padded"]
    q = trace["queries"]
    tree = 4 * nodes * (m + f * g)
    planner = 16 * v
    # Inputs, caller-owned outputs, and an optional alias of the ungated leaves
    # have separate columns. Avoid summing shared inputs twice.
    return dict(
        nodes_bytes=tree,
        tiled_ids_bytes=planner,
        input_bytes=4 * pages * (m + (w + f) * g),
        output_bytes=4 * q * m,
        numerical_ids_and_counts_bytes=8 * q * 4,
        incremental_saved_bytes=planner + f * tree,
        node_adjoint_bytes=tree,
        saved_input_alias_bytes=w * 4 * pages * (m + g),
        prefix_replay_bytes_bound=f * 4 * m * trace["tile"] * trace["longest"],
        forward_flops=parents * ((1 + f) * m + f * g) + pages * w * m + v * (1 + f) * m,
        backward_flops=parents * ((2 + 3 * f) * m + 4 * f * g)
        + pages * w * (3 * m - g)
        + v * (1 + 5 * f) * m,
    )


def cost():
    result = []
    for positions in (16384, 65536, 131072, 262144, 524288):
        p = positions // 16
        for policy in ("additive", "gated"):
            for local in (True, False):
                trace = schedule(p, local, policy == "gated")
                result.append(
                    dict(
                        positions=positions,
                        policy=policy,
                        layout="nearest" if local else "uniform",
                        trace=trace,
                        profiles={str(h): project(p, h, 64, policy, trace) for h in (2, 4)},
                    )
                )
    return dict(rows=result, seed=44117, page_tokens=16, dim=64)


if __name__ == "__main__":
    print(json.dumps(cost(), indent=2, sort_keys=True))
