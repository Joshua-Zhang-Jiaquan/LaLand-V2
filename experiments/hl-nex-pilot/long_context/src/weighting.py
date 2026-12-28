"""Experimental DDP weights for microbatch one. Deliberately outside the pinned trainer."""

from statistics import mean
import json
from pathlib import Path
from laland.hl_data import Corpus


def scales(plain, linked, world=8, share=0.01):
    # Counts refer to unmasked next-token labels across the entire global update.
    if not all(type(n) == int and n > 0 for n in (plain, linked, world)) or not 0 < share < 1:
        raise ValueError("Need plain and linked labels in a global update")
    return world * (1 - share) / plain, world * share / linked


def measure(data, share=0.01):
    ratios = []
    stats = data.report["splits"]["train"]
    if data.width != 16384 or stats["batches"] != 128:
        raise ValueError("wrong training schedule")
    for i in range(128):
        group = [0, 0]
        for j in range(32):
            (p,) = data.window(i * 32 + j)
            group[int(p["task"] != "plain")] += int(p["active"].sum())
        if sum(group) != data.exposure(i, i + 1)["targets"]:
            raise ValueError("wrong global target count")
        a, b = scales(*group, share=share)
        if abs((group[0] * a + group[1] * b) / 8 - 1) > 1e-12:
            raise ValueError("weight mass")
        ratios.append(b / a)
    return dict(
        experiment="simulation only",
        store=data.digest,
        linked_share=share,
        updates=len(ratios),
        min_linked_to_plain=min(ratios),
        max_linked_to_plain=max(ratios),
        mean_linked_to_plain=mean(ratios),
    )


if __name__ == "__main__":
    print(json.dumps(measure(Corpus(Path("store"))), indent=2))
