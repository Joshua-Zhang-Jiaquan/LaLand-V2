"""Bind all four final fits to the same fixture and report paired observations."""
import argparse
import hashlib
import json
from math import fsum, isfinite
from pathlib import Path
import re

from . import binding, statistics
from .design import ARMS, UPDATES, LABELS, quartet, inventory, FAMILIES, LENGTHS, modes


def need(value):
    if not value:
        raise ValueError("inconsistent synthetic comparison")


def _mean(xs):
    return fsum(xs) / len(xs)


def _sha(text):
    need(type(text) is str and re.fullmatch("[0-9a-f]{64}", text))
    return text


def _finite(x):
    return type(x) is float and isfinite(x)


def _controls(obj, keys):
    need(type(obj) is dict and set(obj) == keys)
    need(all(_finite(x) and 0 <= x <= 0.00002 for x in obj.values()))


def _binding(r):
    _controls(r["max_error"], {"future", "no_memory"})
    need(r["panel"] == binding.inventory() and len(r["rows"]) == 8 * binding.LAYOUTS)
    source = {(i, j): q for i in range(binding.LAYOUTS) for j, q in enumerate(binding.panel(i))}
    rows = {}
    for x in r["rows"]:
        i, j, m = x["layout"], x["query"], x["mode"]
        need(type(i) is type(j) is int and (i, j) in source and m in ("intact", "no_memory")
             and set(x) == {"layout", "query", "digest", "mode", "nll", "margin", "greedy", "hits"}
             and (i, j, m) not in rows and x["digest"] == source[i, j].q.digest())
        statistics._quartet(x)
        need(all(t < 96 for t in x["greedy"]))
        rows[i, j, m] = x
    result = {}
    for mode in ("intact", "no_memory"):
        labels, hits, losses, minima = 0, 0, [], []
        fixed_queries, fixed_archives, all_cases = 0, 0, 0
        for i in range(binding.LAYOUTS):
            outcomes, signed = [], []
            for j in range(4):
                item = rows[i, j, mode]
                losses.extend(item["nll"])
                correct = [pred == gold for pred, gold in zip(item["greedy"], LABELS, strict=True)]
                signed.extend(x if y == 91 else -x for x, y in zip(item["margin"], LABELS, strict=True))
                labels += sum(correct)
                hits += sum(item["hits"])
                fixed_queries += int(all(correct))
                outcomes.append([correct[k] for k in source[i, j].row_index])
            by_archive = list(zip(*outcomes, strict=True))
            fixed_archives += sum(all(values) for values in by_archive)
            all_cases += int(all(all(values) for values in by_archive))
            minima.append(min(signed))
        result[mode] = dict(nll=_mean(losses), correct=labels, hits=hits if mode == "intact" else None,
                            fixed_queries=fixed_queries, fixed_archives=fixed_archives,
                            perfect_layouts=all_cases, minimum_signed_margin=minima,
                            strict_layouts=sum(x > 0 for x in minima))
    return result


def report(records, pins):
    need(len(records) == len(pins) == len(ARMS) and len(set(pins)) == 4)
    need(len({r["torch"] for r in records}) == 1 and len({r["parameters"] for r in records}) == 1)
    before = _sha(records[0]["before"])
    initials = {before}
    need(all(r["before"] == before and r["seed"] == 42 for r in records))
    design = inventory()
    need(design == "4a592027b12fae72442f73ba41776cc41f10a64aea326925b099619145e1b72b" and binding.inventory() ==
         "5c121a4e348c0025d2f1daddb9742a572fa6518de235e2b91522731b551b3c9f")
    train, outcomes, matched = {}, {}, []
    inputs = {(i, n): quartet(False, i, n).digest() for i in range(FAMILIES) for n in LENGTHS}
    for arm, raw, pin in zip(ARMS, records, pins, strict=True):
        need(raw["arm"] == arm and raw["generated"] == design)
        need(type(raw["parameters"]) is int and raw["parameters"] > 0)
        _controls(raw["max_error"], {"no_memory", "future", "permutation"})
        after = _sha(raw["after"])
        need(after not in initials)
        initials.add(after)
        fit = raw["training"]
        for key in ("norms", "losses"):
            need(len(fit[key]) == UPDATES and all(_finite(v) and v >= 0 for v in fit[key]))
        need(type(fit["misses"]) is int and 0 <= fit["misses"] <= UPDATES * 4)
        train[arm] = dict(
            sha256=_sha(pin), final_state=after,
            mean_nll_32=[_mean(fit["losses"][i:i+32]) for i in range(0, UPDATES, 32)],
            clipped=sum(norm > 1 for norm in fit["norms"]), misses=fit["misses"],
            max_error=raw["max_error"], binding_error=raw["binding"]["max_error"],
        )
        outcomes[arm] = _binding(raw["binding"])
        for row in raw["records"]:
            need(row["arm"] == arm and row["mode"] in modes(arm)
                 and inputs.get((row["family"], row["length"])) == row["digest"]
                 and all(x < 96 for x in row["greedy"]))
        matched.extend(raw["records"])
    return dict(
        version="tiny-equality-v1", generated_only=True, device="cpu", seed=42, updates=UPDATES,
        torch=records[0]["torch"], parameters=records[0]["parameters"], before=before,
        design=design, secondary=binding.inventory(), training=train,
        primary=statistics.summarize(matched), binding=outcomes,
    )


def read(path, pin):
    data = path.read_bytes()
    need(hashlib.sha256(data).hexdigest() == _sha(pin))
    return json.loads(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--inputs", type=Path, required=True, nargs=4)
    p.add_argument("--sha256", required=True, nargs=4)
    args = p.parse_args()
    runs = [read(path, pin) for path, pin in zip(args.inputs, args.sha256, strict=True)]
    print(json.dumps(report(runs, args.sha256), sort_keys=True, allow_nan=False, indent=2))
