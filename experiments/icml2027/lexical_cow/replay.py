"""Deterministic CPU-only replay of an artificial lexical stream, checked against native code."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from architecture import archive, lexical
from .adapter import lookup
from .index import EVENTS, PERIOD, TABLE_BYTES, Snapshot
from .striped import PARTS, STEP, Striped

SEED = 71414


def fixture(blocks, batch=1):
    """Use random IDs from the entire 18-bit domain with collisions and competing records."""
    if not (1 <= blocks <= lexical.MAX_PAGES // 2 and batch in (1, 2)):
        raise ValueError("fixture geometry")
    rng = torch.Generator(device="cpu").manual_seed(SEED)
    pages = torch.randint(
        0, lexical.BUCKETS, (batch, 2 * blocks, 16), generator=rng, dtype=torch.int32
    )
    # Both odd multipliers yield the same low 18 bits for (0,0) and (131072,131072).
    pages[:, 0::2, :2] = 0
    pages[:, 1::2, :2] = 1 << 17
    pages[:, ::3, 4:7] = 0
    pages[:, ::9, 9:14] = 7
    pages[:, ::17, 10:] = lexical.BUCKETS - 1
    # Occasionally repeat the whole page on both sides of a block.
    pages[:, 1::26] = pages[:, ::26]
    if batch == 2:
        pages[1, :, 2:6] = torch.arange(2 * blocks)[:, None] % 9
    return pages


def expected(blocks, batch=1, striped=False):
    """One serial owner, no dense initial state. Count tensor payload, not hardware traffic."""
    if type(blocks) is not int or not 1 <= blocks <= lexical.MAX_PAGES // 2 or batch not in (1, 2):
        raise ValueError("geometry")
    cadence = STEP if striped else PERIOD
    parts = PARTS if striped else 1
    compactions = blocks // cadence
    table_bytes = batch * TABLE_BYTES // parts
    buffered = retained = compacted = sorted_lanes = query_searches = 0
    for i in range(1, blocks + 1):
        query_searches += batch * lexical.EVENTS * bool(buffered)
        buffered += 1
        sorted_lanes += batch * EVENTS * (1 + buffered)
        if i % cadence == 0:
            compacted += batch * EVENTS * buffered
            if striped:
                sorted_lanes += batch * EVENTS * buffered
            buffered = min(buffered, PERIOD - cadence)
        retained += batch * EVENTS * buffered
    return dict(
        native_snapshot_bytes=blocks * batch * TABLE_BYTES,
        new_snapshot_bytes=retained * 8 + compactions * table_bytes,
        compacted_table_bytes=compactions * table_bytes,
        compacted_rows=compacted,
        sorted_event_lanes=sorted_lanes,
        sort_output_value_and_index_bytes=(sorted_lanes) * 16,
        buffered_query_searches=query_searches,
        compaction_searches=0,
        compaction_predecessor_checks=2 * compacted,
        max_buffered_bytes=batch * 8 * EVENTS * min(blocks, PERIOD - 1),
        final_index_bytes=table_bytes * min(parts, compactions) + batch * 8 * buffered * EVENTS,
        compactions=compactions,
    )


def check(ok, why):
    if not ok:
        raise RuntimeError(why)


@torch.inference_mode()
def replay(blocks=lexical.MAX_PAGES // 2, *, striped=False):
    storage = Striped if striped else Snapshot

    def buffers(snapshot):
        if snapshot is None:
            return ()
        return (snapshot._delta, *snapshot._parts) if striped else (snapshot._delta, snapshot._base)

    pages = fixture(blocks)
    prior = None
    state = None
    snapshots = compactions = 0
    compared = 0
    aged = 0
    for i in range(blocks):
        offset = 2 * i
        pos = torch.tensor([offset])
        # A contiguous prefix contains only committed and currently incoming pages.
        # Native and candidate use the same ordinary frozen rerank and raw ID reads.
        ids = archive.Pages((pages[:, : offset + 2],))
        new = pages[:, offset : offset + 2]
        original, prior = lexical.lookup(new, pos, offset, prior, ids, 1)
        diag = {}
        previous = state
        actual, state = lookup(new, pos, offset, state, ids, 1, diagnostics=diag, storage=storage)
        check(torch.equal(original, actual), "rank mismatch")
        keys = lexical._buckets(new).flatten(1)
        stored = prior.gather(1, keys[..., None].expand(-1, -1, 3))
        check(torch.equal(state.read(keys), stored), "changed row mismatch")
        check(state.pages == offset + 2, "incorrect commit advance")
        stats = diag["lexical_cow"]
        before = buffers(previous)
        fresh = sum(
            x.untyped_storage().nbytes()
            for x in buffers(state)
            if x is not None and all(x is not prior_tensor for prior_tensor in before)
        )
        check(fresh == stats["new_snapshot_bytes"], "storage payload versus diagnostics")
        snapshots += fresh
        compactions += int(stats["compact"])
        if stats["compact"] or i == blocks - 1:
            check(torch.equal(prior, state.dense()), "compaction mismatch")
            compared += 1
        if i and torch.any((actual[..., :2] >= 0) & (actual[..., :2] < offset - 32)):
            aged += 1
    predicted = expected(blocks, striped=striped)
    check(snapshots == predicted["new_snapshot_bytes"], "unexpected produced bytes")
    check(compactions == predicted["compactions"], "unexpected compaction count")
    check(state.resident == predicted["final_index_bytes"], "unexpected retained payload")
    return dict(
        implementation=storage.__name__,
        native_lexical_sha256=hashlib.sha256(Path(lexical.__file__).read_bytes()).hexdigest(),
        seed=SEED,
        positions=blocks * 32,
        blocks=blocks,
        query_blocks_with_old_hit=aged,
        rank_values_compared=blocks * lexical.CANDIDATES,
        posting_values_compared=blocks * EVENTS * 3,
        complete_tables_compared=compared,
        final_table_sha256=hashlib.sha256(prior.numpy().tobytes()).hexdigest(),
        predicted_and_observed_snapshot_bytes=snapshots,
        serial_geometry=predicted,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--striped", action="store_true")
    print(json.dumps(replay(striped=parser.parse_args().striped), sort_keys=True, indent=2))
