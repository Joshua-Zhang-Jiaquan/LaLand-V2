"""Reconcile synthetic CPU receipts with the prospective cost study, without PyTorch."""

import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median

from . import cost

HERE = Path(__file__).resolve().parent
DDP = "ca107096a75e766e1d9cd7a386bbf51dbc1b7e6f584d08414adc7243346562b6"
TIMINGS = "802f7793e3f1279b1d472e630811c4075edd11232c5496c8e66d5807a887a77e"
FILES = ("DESIGN.md", "plan.py", "runtime.py", "benchmark.py", "cost.py")


def need(test, why):
    if not test:
        raise ValueError(why)


def identity(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def distributed(d):
    need(
        d["device"] == "cpu"
        and d["synthetic"] is True
        and d["hardware_qualified"] is False
        and d["backend"] == "gloo"
        and d["autocast"] == "bfloat16"
        and d["world_size"] == 2
        and d["matched_input_loss_gradient_model_adamw"] is True
        and d["batch"] == 8
        and d["no_sync_rows_per_rank"] == 3
        and d["width"] == 256
        and d["plain_positions"] == 1536
        and d["answer_tokens_per_rank"] == [16, 0]
        and d["segment"] == 64
        and d["group"] == 2
        and d["initial_seed"] == 25076,
        "wrong distributed scope",
    )
    for r, key in zip(d["checks"], ("diffusion", "ar"), strict=True):
        need(
            r["decoder"] == key
            and r["hierarchy"] is (key == "diffusion")
            and identity(r["initial"]),
            "variant",
        )
        earlier = r["initial"]
        for i, update in enumerate(r["updates"], 1):
            need(
                all(
                    identity(update[k])
                    for k in (
                        "model",
                        "groups",
                        "moments",
                        "loss",
                        "gradients",
                        "input_and_accumulation_sha256",
                    )
                )
                and update["step"] == i
                and update["model"] != earlier
                and update["parameter_tensors"] > 0
                and all(math.isfinite(update[k]) and update[k] > 0 for k in ("objective", "norm")),
                "missing update evidence",
            )
            need(
                update["route_totals"] == dict(builds=8, bytes=2048, forward=32, replay=48),
                "scope or replay count",
            )
            earlier = update["model"]
        need(len(r["updates"]) == 2, "incomplete rehearsal")
    return d["torch"]


def read_payload(n, segment, sweeps):
    """Recompute cost totals from stream cuts and merges without using budget()."""
    native_calls = sweeps * n // segment
    pages = n // 16
    chunks = []
    reads = 0
    for _ in range(n // segment):
        span = segment // 16
        while chunks and chunks[-1] <= span:
            span += chunks.pop()
        chunks.append(span)
        reads += (segment // 32) * len(chunks)
    return {
        "native": dict(
            lookups=native_calls,
            sorted_events=sweeps * pages * 31,
            posting_writes=native_calls * (6 << 20),
            retained_postings=(n // segment - 1) * (6 << 20),
            raw_gather_bytes=sweeps * reads * 63 * 64,
        ),
        "saved": dict(
            lookups=n // 4096,
            sorted_events=pages * 31,
            posting_writes=n // 4096 * (6 << 20),
            retained_plan=n,
            scratch_raw_bytes=n * 4,
            raw_gather_bytes=n // 32 * 63 * 64,
            read_decoded_bytes=sweeps * (n // 32) * 16 * 8,
        ),
    }


def run(report, n, torch):
    need(
        report["length"] == n
        and report["synthetic"] is True
        and report["hardware_qualified"] is False
        and report["device"] == "cpu"
        and report["threads"] == 1
        and report["clock"] == "process_time_ns"
        and report["protocol"] == "lexical-route-bench-v1"
        and report["torch"] == torch
        and report["source"] == {f: sha(HERE / f) for f in FILES}
        and report["orders"] == [["native", "saved"], ["saved", "native"]] * 2,
        "changed source or timing scope",
    )
    output = []
    digests = {}
    grid = [k for k in cost.sweep_grid() if k[0] == n]
    for c, spec in zip(report["cells"], grid, strict=True):
        _, shape, segment, sweeps = spec
        need(
            tuple(c[k] for k in ("n", "shape", "segment", "sweeps")) == spec
            and c["payload"] == read_payload(n, segment, sweeps) == cost.budget(n, segment, sweeps),
            "work mismatch",
        )
        obs = c["observed"]
        need(
            obs["entries"] == n // 2
            and obs["differences"] == 0
            and obs["bytes"] == n
            and identity(obs["checksum"])
            and 0 <= obs["largest_selected"] <= n // 16 - 4
            and digests.setdefault(shape, obs) == obs,
            "shortlist mismatch",
        )
        t = c["timings_ns"]
        need(
            len(t) == 4
            and all(
                set(row) == {"native", "saved"}
                and all(type(x) is int and x > 0 for x in row.values())
                for row in t
            ),
            "timer inventory",
        )
        output.append(
            dict(
                spec=list(spec),
                native_ms=median(v["native"] for v in t) * 1e-6,
                saved_ms=median(v["saved"] for v in t) * 1e-6,
                median_ratio=median(row["saved"] / row["native"] for row in t),
                ratios=[row["saved"] / row["native"] for row in t],
            )
        )
    need(len({o["checksum"] for o in digests.values()}) == 2, "distinct stream digests")
    return output, digests


def all_runs(folder, version):
    results = []
    for n in cost.WIDTHS:
        observations = []
        for label in ("a", "b"):
            value = json.loads((folder / f"rr-bench-{label}-{n}.json").read_bytes())
            observations.append(run(value, n, version))
        (a, left), (b, right) = observations
        need(left == right and a != b, "missing repeated or independent timing")
        for u, v in zip(a, b, strict=True):
            need(u["spec"] == v["spec"], "changed fixture")
            results.append([u, v])
    need(len(results) == 26, "incomplete grid")
    return results


def aggregate(rows):
    output = []
    for segment, sweeps in ((2048, 2), (4096, 2), (4096, 3)):
        pairs = [pair for pair in rows if pair[0]["spec"][2:] == [segment, sweeps]]
        output.append(
            dict(
                segment=segment,
                sweeps=sweeps,
                timings_per_run=4 * len(pairs),
                trials=[
                    dict(
                        median_of_cell_ratios=median(pair[j]["median_ratio"] for pair in pairs),
                        worst_cell=max(pair[j]["median_ratio"] for pair in pairs),
                        best_cell=min(pair[j]["median_ratio"] for pair in pairs),
                        improved_cells=sum(pair[j]["median_ratio"] < 1 for pair in pairs),
                        improved_pairs=sum(y < 1 for pair in pairs for y in pair[j]["ratios"]),
                    )
                    for j in (0, 1)
                ],
            )
        )
    return output


def verify(root=HERE):
    source = root / "ddp.json"
    need(sha(source) == DDP, "changed distributed evidence")
    version = distributed(json.loads(source.read_bytes()))
    folder = root / "timings"
    need(sha(root / "timings.sha256") == TIMINGS, "timing manifest")
    pins = {}
    for row in (root / "timings.sha256").read_text().splitlines():
        pin, name = row.split("  ")
        need(
            identity(pin)
            and name not in pins
            and re.fullmatch(r"rr-bench-[ab]-[0-9]+\.json", name),
            "bad timing manifest",
        )
        pins[name] = pin
    names = {f"rr-bench-{label}-{n}.json" for n in cost.WIDTHS for label in ("a", "b")}
    need(
        set(pins) == names == {f.name for f in folder.iterdir()}
        and all(
            (folder / k).is_file() and not (folder / k).is_symlink() and sha(folder / k) == v
            for k, v in pins.items()
        ),
        "changed or missing timing evidence",
    )
    rows = all_runs(folder, version)
    return dict(cells=rows, summary=aggregate(rows))


def table(data):
    print(
        "| Positions | IDs | Cut | Visits | Native A | Saved A | Median ratio A | Native B | Saved B | Median ratio B |"
    )
    print("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a, b in data["cells"]:
        values = [str(k) for k in a["spec"]]
        for u in (a, b):
            values.extend(
                [f"{u['native_ms']:.2f}", f"{u['saved_ms']:.2f}", f"{u['median_ratio']:.3f}"]
            )
        print("| " + " | ".join(values) + " |")


if __name__ == "__main__":
    from argparse import ArgumentParser

    arg = ArgumentParser(allow_abbrev=False)
    arg.add_argument("--table", action="store_true")
    options = arg.parse_args()
    details = verify()
    if options.table:
        table(details)
    else:
        print(json.dumps(details["summary"], indent=2, sort_keys=True))
