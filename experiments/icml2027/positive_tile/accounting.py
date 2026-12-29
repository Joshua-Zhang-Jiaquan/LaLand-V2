"""Prospective index arithmetic. No corpus, model, token tensors or scheduler calls."""

from collections import Counter
from random import Random
from pathlib import Path
import argparse
import json

from .plan import settings, layout, request

ROUTES = ("uniform", "recent", "repeated")
OUTPUT = Path(__file__).with_name("arithmetic.json")


def trace(pages, cut, route):
    """The original uniform and nearest-address schedules, plus repeated distant keys."""
    if (
        type(cut) is not int
        or type(pages) is not int
        or cut < 2
        or pages < cut
        or pages % cut
        or cut % 2
        or route not in ROUTES
    ):
        raise ValueError("expected whole cuts with even page count and a known route")
    rng = Random(44117)
    for i in range(0, pages, cut):
        row = []
        for stop in range(i, i + cut, 2):
            if not stop:
                row.append((stop, ()))
                continue
            n = min(2, stop - 1)
            if route == "recent":
                old = range(stop - 2, stop - 2 - n, -1)
            elif route == "uniform":
                old = rng.sample(range(stop - 1), n)
            else:
                old = range(n)
            row.append((stop, (stop - 1, *old)))
        yield row


def measure(pages, chunk, cut, route, *, mode="factor", tile=32):
    settings(tile, mode)
    if type(chunk) is not int or chunk <= 0:
        raise ValueError("positive chunk required")
    cost = Counter()
    peak = Counter()
    repeats = Counter()
    for calls in trace(pages, cut, route):
        for j in range(0, len(calls), tile):
            requests = {}
            lengths = {}
            seen = Counter()
            for stop, holes in calls[j : j + tile]:
                cost["queries"] += 1
                # Latest page is always exact, so the last partial chunk is included.
                for start in sorted({p // chunk * chunk for p in holes}):
                    r = request(start, min(stop, start + chunk), stop, holes, mode)
                    lengths[start] = max(lengths.get(start, 0), r.length)
                    requests.setdefault(r, len(requests))
                    cost["local_visits"] += 1
                    cost["contracted_local_pages"] += r.kept
                    cost["visible_local_pages"] += r.length
                    if start + r.length != stop:
                        seen[start] += 1
            offset = 0
            offsets = {}
            for start, n in lengths.items():
                offsets[start] = offset
                offset += n
            repeats.update(seen.values())
            row = layout(requests, offsets)
            cost.update(row.work)
            peak["raw_pages"] = max(peak["raw_pages"], offset)
            peak["projected_pages"] = max(peak["projected_pages"], len(row.pages))
            peak["group_terms"] = max(
                peak["group_terms"], max((len(g.retained) for g in row.groups), default=0)
            )
    # Per head and per feature-value coordinate. Ignore gates, gathering, summaries and backward.
    before = 16 * cost["contracted_local_pages"]
    after = 16 * (cost["direct_pages"] + cost["projected_pages"]) + cost["factored_terms"]
    return dict(
        queries=cost["queries"],
        local_visits=cost["local_visits"],
        distinct_requests=cost["unique_locals"],
        groups=cost["groups"],
        direct_pages=cost["direct_pages"],
        projected_pages=cost["projected_pages"],
        factored_terms=cost["factored_terms"],
        contracted_local_pages=cost["contracted_local_pages"],
        visible_local_pages=cost["visible_local_pages"],
        reference_terms=before,
        proposed_terms=after,
        proposed_over_reference=round(after / before, 8) if before else None,
        old_chunk_visits_per_tile={str(k): v for k, v in sorted(repeats.items())},
        max_per_tile=dict(peak),
    )


def reference():
    return dict(
        pages=32768,
        tokens_per_page=16,
        tile=32,
        measured_time=False,
        inputs="indices only",
        cases=[
            dict(cut=cut, chunk=c, route=route, **measure(32768, c, cut, route))
            for cut in (8, 64)
            for c in (8, 16)
            for route in ROUTES
        ],
    )


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = json.dumps(reference(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.check:
        if OUTPUT.read_text() != text:
            raise SystemExit("changed arithmetic")
        print("Reproduced the twelve index schedules")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
