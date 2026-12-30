"""Reconcile the four nominated arms against five immutable public inputs."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "results/icml2027"
SUMMARY = "71cc1f231d98094945d467541d7bb9d3cf5c4c1c8cb4babcbce93eb458c236c0"
REPORTS = {
    "s37-sparse-s42": "eebdfce1e8c2a02211559205df500b44f9cafa0b1c604384a30b008567856a78",
    "s27-flat-s42": "62ec69484afd8536552e19f95c6f1799f07ce2c029ed26b94160ecbd75995148",
    "s30-flat-ar-loop-s42": "d7b6b3a6b476cf4bc8a70cb19f5a27cf2fd93028bc1ce72afae9abcf7e419236",
    "s28-flat-loop-s42": "663dda4924e08d747e80d01754f746d233ae9b73539163f28770d7a1d1ea3a25",
}
STEPS = (128, 256, 384, 512)
EXPOSURE = dict(step=512, seed=42, positions=268435456, split="development")
PANEL = "214f5ce73b76a915f2a27026cdfb9a7b8d6ad7ffa026a03a56e34c53d0095dd2"
BINDINGS = "1095113ea939dfaf1c5447d24951eaf89c2c5bc457091ba0a589aa7a8238ffcb"
DOMAINS = ("english", "chinese", "math", "qa")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fields(data, **expected):
    for name, value in expected.items():
        require(type(data[name]) is type(value) and data[name] == value, f"unexpected {name}")


def pinned(path, digest):
    content = path.read_bytes()
    require(hashlib.sha256(content).hexdigest() == digest, f"source changed at {path.name}")
    return json.loads(content)


def inventory(summary):
    fields(summary, **EXPOSURE, protocol="public-shortlist-audit-v1", status="complete_inventory",
           selection_ready=False, matched_cost=False, qualified=32, reviewed_components=32,
           missing_reports=[], missing_clocks=[])
    components = summary["components"]
    require(len(components) == 32 and len(summary["objectives"]["reports"]) == 6, "inventory")
    for group, pair in (("single", list(REPORTS)[:2]), ("loop", list(REPORTS)[2:])):
        require(summary["development_picks"][group] == pair, "nominee identity")
        order = summary["language_order"][group]
        require(order[0] == pair[0] and pair[1] in order[1:], "nominee order")
        require(components[pair[1]]["net_count"] == max(
            components[name]["net_count"] for name in order[1:]), "recovery nomination")
    return components


def curve(report, decoder):
    points = {}
    for row in report["intervals"]:
        step = row["last"]
        if step not in STEPS:
            continue  # The additional clock-triggered evaluations differ across arms.
        require(step not in points, "duplicate common step")
        fields(row, positions=step * 524288)
        d = row["development"]
        fields(d, split="development", world=8, span=16384, decoder=decoder,
               protocol="causal-prefix-v1", panel=PANEL)
        losses = {key: d["domains"][key]["long"]["nll"] for key in DOMAINS}
        fields(d, causal=sum(losses.values()) / len(DOMAINS))
        fields(d["metrics"]["long"], nll=d["causal"])
        points[step] = d
    require(set(points) == set(STEPS), "missing common step")
    return points


def exact_count(metric, n):
    fields(metric, queries=n)
    count = metric["learned"]["exact"] * n
    require(0 <= count <= n and int(count) == count, "invalid exact count")
    return int(count)


def answers(d, component):
    fields(d, retrieve=True)
    linked = d["linked"]
    fields(linked, oracle=False, bindings=BINDINGS)
    overall = linked["overall"]
    fields(overall, documents=32, tokens=1999)
    fields(overall["learned"], causal_nll=component["linked_nll"])
    exact = exact_count(overall, 512)
    tasks = linked["tasks"]
    require(set(tasks) == {"math", "related", "span", "update"}, "linked tasks")
    require(exact == sum(exact_count(m, 128) for m in tasks.values()), "linked total")
    net = {}
    for lang in DOMAINS[:2]:
        trial = d["domains"][lang]
        require(0 <= trial["removed"] <= 20 and 0 <= trial["exact"] <= 20, "probe count")
        net[lang] = trial["exact"] - trial["removed"]
        fields(trial, net=net[lang])
    fields(component, net=net, net_count=sum(net.values()))
    return dict(linked_exact_512=exact, linked_queries=512, net_en_512=net["english"],
                net_zh_512=net["chinese"], net_total_512=sum(net.values()), probes=40)


def extract(name, component, report):
    fields(report, **EXPOSURE, status="complete", world=8, checkpoint=component["checkpoint"],
           source=component["source"])
    fields(report["receipt"], id=name, **{k: component[k] for k in ("commit", "spec", "release")})
    fields(report["recipe"], id=name)
    recipe = json.dumps(report["recipe"], sort_keys=True, separators=(",", ":")).encode()
    arch = report["recipe"]["architecture"]
    code = name[:3].upper()
    decoder = "ar" if code in ("S37", "S30") else "diffusion"
    rounds = 2 if code in ("S30", "S28") else 1
    fields(arch, size="200m", decoder=decoder)
    require(arch.get("rounds", 1) == rounds, "update count")
    if code == "S37":
        fields(arch, family="sparse")
    else:
        fields(arch, retrieval="lexical", hierarchy=False)

    points = curve(report, decoder)
    end = points[512]
    profile = report["profiles"][0]["profile"]
    fields(profile, first=21, last=120, measured=100, warmup=20, width=16384)
    rate = profile["training_throughput"]
    fields(report["profiles"][0]["cost"], measured_positions_per_second=rate,
           world=8, sampled_positions=524288, width=16384)
    fields(component, qualified=True, report_sha256=REPORTS[name], rounds=rounds,
           decoder=decoder, recipe=hashlib.sha256(recipe).hexdigest(), rate=rate,
           by_domain={k: end["domains"][k]["long"]["nll"] for k in DOMAINS}, nll=end["causal"])
    short = end["metrics"]["short"]["nll"]
    fields(end["metrics"], short_minus_full_nll=short - end["causal"])
    return dict(
        screen=code, run_id=name, reader="sparse" if code == "S37" else "lexical",
        decoder=decoder, state_updates=rounds, seed=42, span=16384, positions_512=report["positions"],
        **{f"causal_nll_{s}": points[s]["causal"] for s in STEPS},
        short_nll_512=short, **answers(end, component),
        positions_per_second=rate, profile_start=profile["first"], profile_end=profile["last"],
        h100_count=report["world"], report_sha256=REPORTS[name], checkpoint_sha256=report["checkpoint"],
    )


def records():
    components = inventory(pinned(ROOT / "qualification/shortlist-38.json", SUMMARY))
    return [extract(name, components[name], pinned(ROOT / "screens" / f"{name}.json", digest))
            for name, digest in REPORTS.items()]
