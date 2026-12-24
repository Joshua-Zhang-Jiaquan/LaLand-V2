"""Paired, stratified comparisons with separate development and locked-panel gates."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .hl_checkpoint import publish
from .hl_config import VARIANTS, digest, recipe
from .hl_panel import checkpoint_track, fingerprint, item_digest, reference_pin


def observations(a, b):
    if a["suite"] != b["suite"]:
        raise ValueError("Different evaluation suites")
    panel = a["suite"] == "panel"
    keys = ("panel", "track", "batch") if panel else ("data", "draws")
    if any(a[k] != b[k] for k in keys):
        raise ValueError("Incompatible comparisons")

    def keyed(r):
        d = {(i["domain"], i["id"]): i for i in r["items"]}
        if not d or len(d) != len(r["items"]):
            raise ValueError("Duplicate or empty observations")
        return d

    left, right = keyed(a), keyed(b)
    if left.keys() != right.keys():
        raise ValueError("Match identical items")
    groups = defaultdict(list)
    for key in sorted(left):
        x, y = left[key], right[key]
        if panel:
            if type(x["correct"]) is not bool or type(y["correct"]) is not bool:
                raise ValueError("Invalid binary outcome")
            groups[key[0]].append(((int(x["correct"]) - int(y["correct"])) * 100, 1))
        else:
            if x["tokens"] != y["tokens"] or x["tokens"] < 1 or x.get("mask") != y.get("mask"):
                raise ValueError("Different masks")
            groups[key[0]].append(((y["nll"] - x["nll"]) * x["tokens"], x["tokens"]))
    if set(groups) != {"english", "chinese", "math", "code" if panel else "qa"}:
        raise ValueError("Need all four domains")
    return groups


def paired(a, b, draws=10000):
    groups = observations(a, b)
    panel = a["suite"] == "panel"
    rng = np.random.default_rng(20261223)
    means = {}
    boot = np.zeros(draws)
    for name, obs in sorted(groups.items()):
        data = np.asarray(obs, dtype=float)
        if not np.isfinite(data).all():
            raise ValueError("Invalid scores")
        means[name] = float(data[:, 0].sum() / data[:, 1].sum())
        for j in range(0, draws, 64):
            n = min(draws - j, 64)
            chosen = rng.integers(0, len(obs), size=(n, len(obs)))
            vals = data[chosen].sum(1)
            boot[j : j + n] += vals[:, 0] / vals[:, 1] / 4
    ci = np.percentile(boot, [2.5, 97.5]).tolist()
    return dict(
        domain_gains=means,
        gain=sum(means.values()) / 4,
        ci95=ci,
        quality=ci[0] > 0 and (not panel or min(means.values()) >= -2),
    )


def confirmation_contract(pairs):
    """Allow weights and seeds to change, keeping both arms and scored tokens fixed."""
    common = ("size", "step", "data", "draws", "tokenizer", "source", "horizon", "precision")
    arm = ("model", "config", "history", "velocity", "branch")
    checkpoints = set()
    reference = pairs[0][0]

    def samples(r):
        return sorted((i["domain"], i["id"], i["tokens"], i.get("mask")) for i in r["items"])

    expected = samples(reference)
    if not expected or any(not row[-1] for row in expected):
        raise ValueError("Missing confirmation target masks")
    for left, right in pairs:
        for r, first in zip((left, right), pairs[0]):
            if (
                r.get("fixture") is not False
                or r.get("suite") != "confirmation"
                or r.get("split") != "confirmation"
                or r.get("phase") != "train"
                or r.get("size") not in ("pilot", "full")
                or r.get("model") not in VARIANTS
                or type(r.get("history")) is not bool
                or type(r.get("velocity")) is not bool
                or not isinstance(r.get("config"), dict)
                or r["config"].get("size") != r["size"]
                or any(r.get(k) is None for k in common + arm)
                or (r["branch"] > 0 and not r.get("foundation"))
                or not 0 <= r["branch"] < r["step"] <= r["horizon"]
                or type(r.get("seed")) is not int
                or not r.get("checkpoint")
                or r["checkpoint"] in checkpoints
            ):
                raise ValueError(
                    "Require distinct non-fixture training checkpoints and full confirmation metadata"
                )
            checkpoints.add(r["checkpoint"])
            if (
                any(r[k] != reference[k] for k in common)
                or any(r[k] != first[k] for k in arm)
                or samples(r) != expected
            ):
                raise ValueError("Confirmation arm, protocol or target masks changed")
        if left.get("foundation") != right.get("foundation") or left["branch"] != right["branch"]:
            raise ValueError("Unmatched confirmation foundations")
        if all(left[k] == right[k] for k in arm):
            raise ValueError("Require distinct candidate and control arms")


def hierarchical(pairs, draws=10000):
    """Resample seeds, then the same paired questions for every sampled seed."""
    base = pairs[0][0]
    if base["suite"] == "confirmation":
        confirmation_contract(pairs)

    def ids(r):
        return sorted((i["domain"], i["id"]) for i in r["items"])

    if len({x["seed"] for x, _ in pairs}) != len(pairs):
        raise ValueError("Duplicate training seed")
    for x, y in pairs:
        if x["seed"] != y["seed"] or x["suite"] != base["suite"] or ids(x) != ids(base):
            raise ValueError("Seed panel drift")
    groups = [observations(*pair) for pair in pairs]
    rng = np.random.default_rng(20261223)
    bootstrap = np.zeros(draws)
    trials = rng.integers(0, len(groups), (draws, len(groups)))
    for domain in groups[0]:
        values = np.array([g[domain] for g in groups])
        for j in range(0, draws, 32):
            seeds = trials[j : j + 32]
            questions = rng.integers(0, values.shape[1], (len(seeds), values.shape[1]))
            counts = values[seeds[:, :, None], questions[:, None, :]].sum(2)
            bootstrap[j : j + len(seeds)] += (counts[:, :, 0] / counts[:, :, 1]).mean(1) / 4
    return np.percentile(bootstrap, [2.5, 97.5]).tolist()


def cost(r):
    seconds = np.asarray([x["seconds"] for x in r["items"]])
    hits = sum(x["correct"] for x in r["items"])
    gpu = sum(x["gpu_seconds"] for x in r["items"])
    if (
        not hits
        or gpu <= 0
        or not math.isfinite(gpu)
        or not (seconds > 0).all()
        or not np.isfinite(seconds).all()
    ):
        return None
    return dict(gpu_sec_per_correct=gpu / hits, p95=float(np.percentile(seconds, 95)))


def same_hardware(a, b):
    return (
        a["hardware"]["gpus"] > 0
        and b["hardware"]["gpus"] > 0
        and all(
            a["hardware"][k] == b["hardware"][k]
            for k in ("model", "precision", "context", "cuda", "torch")
        )
    )


def fixed(r):
    if r["suite"] != "cost" or r["output_tokens"] != 256 or r["repeats"] < 3 or r["requests"] < 100:
        raise ValueError("Insufficient timing runs")
    result = {}
    for length in (512, 2048, 4096):
        cells = [s for s in r["samples"] if s["length"] == length]
        if any(sum(s["repeat"] == i for s in cells) * r["batch"] < 100 for i in range(3)):
            raise ValueError("Insufficient requests")
        times = [s["seconds"] for s in cells]
        if not all(0 < t < math.inf for t in times):
            raise ValueError("Invalid timing")
        result[length] = float(np.mean(times)) * r["hardware"]["gpus"] / r["batch"]
    return result


SERVING_SHARED = (
    "data",
    "size",
    "source",
    "tokenizer",
    "seed",
    "branch",
    "foundation",
    "horizon",
    "step",
    "precision",
)
SERVING_ARM = ("checkpoint", "model", "config", "history", "velocity")


def serving_control(candidate, timing, control):
    """Control A shares the actual L architecture and the seed's foundation. F is separate."""
    if candidate.get("size") not in ("full", "pilot") or candidate.get("model") not in (
        "slow",
        "iterative",
        "diffusion",
    ):
        raise ValueError("Expected a production H/L candidate")
    expected = recipe(candidate["size"])
    for report in (candidate, timing, control):
        config = report.get("config")
        if (
            not isinstance(config, dict)
            or any(
                config.get(k) != expected[k]
                for k in ("family", "version", "size", "low", "split", "head", "ranks", "vocab")
            )
            or type(config.get("text_vocab")) is not int
            or not 0 < config["text_vocab"] <= config["vocab"]
        ):
            raise ValueError("Require the matching L architecture, not the larger causal control")
        if (
            report.get("fixture") is not False
            or report.get("phase") != "train"
            or not report.get("checkpoint")
            or not report.get("foundation")
            or any(report.get(k) is None or report[k] != candidate[k] for k in SERVING_SHARED)
            or type(report.get("history")) is not bool
            or type(report.get("velocity")) is not bool
            or not config.get("context")
            or any(config.get(k) != candidate["config"].get(k) for k in ("context", "text_vocab"))
        ):
            raise ValueError("Unmatched serving provenance")
    if (
        control.get("model") != "low"
        or control["checkpoint"] == candidate["checkpoint"]
        or control.get("history") is not False
        or control.get("velocity") is not False
        or any(timing.get(k) != candidate.get(k) for k in SERVING_ARM)
    ):
        raise ValueError("Mismatched serving checkpoints")


def verify_panel(a, b, t, low):
    lock = a.get("lock")
    if (
        not isinstance(lock, dict)
        or not fingerprint(lock.get("contract"))
        or lock != b.get("lock")
        or a.get("suite") != "panel"
        or b.get("suite") != "panel"
    ):
        raise ValueError("Missing or inconsistent locked panel")
    track = lock.get("track")
    pin = reference_pin(lock.get("references"), track)
    if any(b.get(k) != pin[k] for k in ("model", "revision", "checkpoint")):
        raise ValueError("Wrong pinned Qwen reference")
    for report in (a, b):
        if (
            report.get("track") != track
            or report.get("panel") != digest(lock)
            or len(report["items"]) != lock.get("count")
            or item_digest(report["items"]) != lock.get("items")
        ):
            raise ValueError("Changed track or locked panel items")
    posts = []
    for report in (a, t, low):
        meta = report.get("checkpoint_meta")
        if (
            not isinstance(meta, dict)
            or digest(meta) != report.get("checkpoint")
            or report.get("track") != track
            or meta.get("step") != report.get("step")
            or meta.get("source") != report.get("source")
            or not isinstance(meta.get("run"), dict)
        ):
            raise ValueError("Changed serving checkpoint identity or track")
        run = meta["run"]
        if run.get("variant") != report.get("model") or any(
            run.get(k) != report.get(k)
            for k in (
                "config",
                "history",
                "velocity",
                "phase",
                "seed",
                "foundation",
                "branch",
                "horizon",
                "data",
                "tokenizer",
            )
        ):
            raise ValueError("Report disagrees with checkpoint metadata")
        posts.append(checkpoint_track(meta, track))
    if track == "post" and (
        posts[0]["base_checkpoint"] == posts[2]["base_checkpoint"]
        or any(posts[0][key] != posts[2][key] for key in ("protocol", "data"))
    ):
        raise ValueError("Mismatched post-training provenance")


def promote(candidate, reference, timing, low):
    if any(set(r) != {1, 8} for r in (candidate, reference, timing, low)):
        raise ValueError("Require both serving batches")
    cells = {}
    for batch in (1, 8):
        a, b, t, lonly = [r[batch] for r in (candidate, reference, timing, low)]
        serving_control(a, t, lonly)
        verify_panel(a, b, t, lonly)
        if any(r["batch"] != batch for r in (a, b, t, lonly)):
            raise ValueError("Mislabeled serving batch")
        if any(
            r[1].get(k) != r[batch].get(k)
            for r in (candidate, timing, low)
            for k in SERVING_ARM + SERVING_SHARED
        ):
            raise ValueError("Serving provenance drift between batches")
        if not all(same_hardware(a, r) for r in (b, t, lonly)):
            raise ValueError("Check matched hardware")
        if any(r.get("fixture", False) for r in (a, b, t, lonly)):
            raise ValueError("Fixture results cannot promote")
        if b["checkpoint"] != reference[1]["checkpoint"]:
            raise ValueError("Mixed variants across batches")
        if any(
            r[batch]["track"] != r[1]["track"] or r[batch]["panel"] != r[1]["panel"]
            for r in (candidate, reference)
        ):
            raise ValueError("Panel drift between batches")
        q = paired(a, b)
        ca, cb = cost(a), cost(b)
        x, y = fixed(t), fixed(lonly)
        ok = bool(
            ca and cb and all(ca[k] <= cb[k] for k in ca) and all(x[k] <= 1.3 * y[k] for k in x)
        )
        cells[batch] = dict(**q, candidate=ca, reference=cb, matched_cost=ok, fixed=x, low=y)
    return dict(passed=all(v["quality"] and v["matched_cost"] for v in cells.values()), cells=cells)


def read(path):
    return json.loads(path.read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    index = read(a.runs)

    def resolve(x):
        return read(a.runs.parent / x)

    if "panel" in index:

        def cells(key):
            data = [resolve(file) for file in index[key]]
            if len(data) != 2:
                raise ValueError("Supply exactly two serving reports per arm")
            return {r["batch"]: r for r in data}

        result = promote(*[cells(k) for k in ("panel", "reference", "cost", "low")])
    else:
        pairs = []
        matched = []
        for left, right in index["pairs"]:
            x, y = resolve(left), resolve(right)
            if x["seed"] != y["seed"]:
                raise ValueError("Mismatched seeds")
            matched.append((x, y))
            pairs.append(
                dict(
                    seed=x["seed"],
                    candidate_model=x.get("model"),
                    control_model=y.get("model"),
                    candidate_config=digest(x.get("config")),
                    control_config=digest(y.get("config")),
                    candidate=x["checkpoint"],
                    control=y["checkpoint"],
                    suite=x["suite"],
                    **paired(x, y),
                )
            )
        result = dict(comparisons=pairs, failed=index.get("failed", []))
        if len(matched) > 1:
            ci = hierarchical(matched)
            result["hierarchical_ci95"] = ci
            result["confirmation_quality"] = (
                all(x["suite"] == "confirmation" for x, _ in matched)
                and {x["seed"] for x, _ in matched} == {42, 43, 44}
                and sum(r["gain"] > 0 for r in pairs) >= 2
                and ci[0] > 0
            )
    if a.out:
        publish(a.out, result)
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
