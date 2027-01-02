"""Reconcile public scorer, list membership and isolated CPU results."""

from hashlib import sha256
import json
import math

from cycle_four_records import BASE, ROOT, need

TEX = ROOT / "results/reranker.tex"
TEMPLATE = ROOT / "reranker_template.tex"
PLAN, REG, VALID, RESULT = ("competition/" + name for name in (
    "DESIGN.md", "registration.json", "training-validation.json", "result.json"))
SPLIT, GROUPS, COUNTS, BANDS = ("repeat_support/" + name for name in (
    "DESIGN.md", "result.json", "SUPPORT.md", "PAIRED.md"))
CLOCK, TIMING = "matched_increment/DESIGN.md", "matched_increment/TIMING.md"
SOURCES = {
    PLAN: "26e0ec635beeb5f9d77bc8f2cb52dae41e5ea57d18358669839fb244cb143e34",
    REG: "6c571772a49e0e2ee357844fd632ee4cfd6cf757997a20d14447b5b8fc34cd85",
    VALID: "201e6d8fa16d22222fdcad045cd6bd15c505c8a115839ad435e4703aa79deda6",
    RESULT: "a469e1fb88d7792c8bd5deda458199fdfbeea069b9248c8a9a1ea9c25dbd5106",
    SPLIT: "dacf1aacd23d84a3591584a0132c573f0930f047462f3f183d0b4bc8936aaf5d",
    GROUPS: "0867d390df1d50cd247c5031d0a17be63eb2e7893cfc7e34bbd23ec1c80c82d3",
    COUNTS: "5d3a97d80ad4c211933c31299a91c8fc91fbcc2333e69a818f30938ff3c8f873",
    BANDS: "754a47d0583d833a198fa93a7216510f0fbff9547648393faf572373464c3112",
    CLOCK: "6770c5aa7bd0633cca1b6ffd47fc063a23490a6b753a8996d9d9e3e5cb9399fa",
    TIMING: "3caf29ec2b4bbbe5a3b88ded190a3032c1c274e85752eb9a89082ca5b6d549d7",
}
SHARED = set()
DOMAINS = ("English", "Chinese", "math", "QA")
PAIRS = ("SO", "SF", "SU", "OF", "OU", "FU", "AU", "BU", "RU", "XU")
ROWS = ("S", "R", "X", "O", "F", "A", "B")
N = 64 * 256
REPEAT = ("both", "sketch_only", "context_only", "neither")
DIFF = "both_minus_context_only"


def load():
    data = {}
    for key, pin in SOURCES.items():
        raw = (BASE / key).read_bytes()
        need(sha256(raw).hexdigest() == pin)
        data[key] = json.loads(raw) if key.endswith(".json") else raw.decode()
    return data


def close(x, y):
    need(type(x) in (int, float) and math.isfinite(x) and abs(x - y) <= 2e-12)


def alignment(d):
    """Trace the three fits through training validation to both frozen studies."""
    reg, val, c, s = (d[key] for key in (REG, VALID, RESULT, GROUPS))
    src, valid, run, split = reg["source"], val["binding"], c["binding"], s["binding"]
    prior = run["prior"]
    need(src["documents"] == 192 and src["targets"] == 192 * 256
         and val["documents"] == 48 and val["targets"] == 48 * 256
         and valid["order"] == "192:240" and run["order"] == "0:64")
    need(src["sources"] == valid["dependencies"] == run["sources"]
         and src["sources"][PLAN] == SOURCES[PLAN]
         and split["sources"][SPLIT] == SOURCES[SPLIT]
         and split["sources"][CLOCK] == SOURCES[CLOCK])
    need(valid["fit"] == SOURCES[REG] and valid["records"] == reg["records"]
         and run["train_validation"] == SOURCES[VALID] and valid["driver"] == run["driver"]
         and src["projection"] == valid["transform"] == prior["transform"]
         and src["base"] == valid["prior"] == prior["fit"])
    need(reg["heads"] == valid["parameters"] == run["model"]
         and set(reg["heads"]) == set(reg["modes"]) == {"once", "fixed", "update"}
         and len(set(reg["heads"].values())) == 3)
    for epochs in reg["modes"].values():
        need(len(epochs) == 32)
        for j, row in enumerate(epochs, 1):
            need((row["epoch"], row["step"], row["updates"]) == (j, 48 * j, 48)
                 and row["targets"] == src["targets"] and row["candidates"] == src["candidates"])
    need(prior["seed"] == 42 and prior["step"] == 11778 and prior["model"] == split["model"]
         and run["input"] == split["prerequisite"] and c["panel_digest"] == s["panel_digest"]
         and c["linked_targets"] == prior["targets"] == split["input"] == s["linked_targets"])
    work = c["work"]
    need(0 < work["max_width"] <= 79 and work["mass"] <= 1e-12
         and work["mutations"] > 0 and work["prefix"] == work["vs_stable"] == 0)
    need(all(0 <= x <= 1e-12 for x in s["maximum"].values()))


def family(band, check, n):
    """Use the archived paired resampling statistics, without private histories."""
    need((band["documents"], band["targets"], band["draws"], band["seed"])
         == (64, N, 20000, 177313))
    need(len(band["effects"]) == check["effects"] == n
         and check["constant"] == sum(e["descriptive"] for e in band["effects"])
         and 0 <= check["maximum"] <= 1e-12 and band["critical"] > 0)
    close(band["critical"], check["critical"])
    for effect in band["effects"]:
        need(set(effect["domains"]) == set(DOMAINS) and effect["sd"] >= 0
             and effect["descriptive"] is (effect["sd"] == 0))
        close(effect["mean"], math.fsum(effect["domains"].values()) / 4)
        lo, hi = effect["simultaneous"]
        radius = band["critical"] * effect["sd"]
        close(lo, effect["mean"] - radius)
        close(hi, effect["mean"] + radius)


def scorer(c):
    b = c["comparison"]
    body = {k: v for k, v in b.items() if k != "sha256"}
    need(b["protocol"] == "MAIN-COMPETITION")
    levels = b["readers"]
    need(set(levels) == set(ROWS) | {"U"})
    for level in levels.values():
        domains = level["domains"]
        need(set(domains) == set(DOMAINS))
        for row, size in [(level, N)] + [(x, N // 4) for x in domains.values()]:
            need(row["documents"] == size // 256 and row["targets"] == size
                 and type(row["hits"]) is int and 0 <= row["hits"] <= size and row["nll"] >= 0)
            close(row["hit_rate"], row["hits"] / size)
        close(level["nll"], math.fsum(x["nll"] for x in domains.values()) / 4)
        need(level["hits"] == sum(x["hits"] for x in domains.values()))
    gains = {}
    for key in ("loss", "hit"):
        family(b[key], c["independent"][key], 10)
        gains[key] = dict(zip(PAIRS, b[key]["effects"]))
        for (left, right), e in gains[key].items():
            need((e["label"], e["left"], e["right"]) == (left + "->" + right, left, right))
            need(set(e["by_domain"]) == set(DOMAINS) and not e["descriptive"])
            a, z = levels[left], levels[right]
            for domain in (None, *DOMAINS):
                first, last, report, mean = (a, z, e, e["mean"]) if domain is None else (
                    a["domains"][domain], z["domains"][domain],
                    e["by_domain"][domain], e["domains"][domain])
                need(sum(report[k] for k in ("wins", "losses", "ties")) == first["documents"])
                if key == "loss":
                    close(mean, first["nll"] - last["nll"])
                else:
                    transitions = report["transitions"]
                    change = last["hits"] - first["hits"]
                    need(transitions["gains"] - transitions["losses"] == change)
                    close(mean, change / first["targets"])
    passed = {}
    for pair, loss in gains["loss"].items():
        passed[loss["label"]] = (loss["mean"] >= .01 and loss["simultaneous"][0] > 0
                                 and gains["hit"][pair]["simultaneous"][1] >= 0)
    refresh = all(passed[a + "->U"] for a in "SOFAB")
    need(b["material"] == passed and b["decisions"] == {
        "refresh_priority": refresh, "one_step_fallback": not refresh and passed["S->O"],
        "fixed_pool_over_S": passed["S->F"], "refresh_over_R": passed["R->U"]})
    need(not refresh and passed["S->O"] and passed["A->U"] and passed["B->U"])
    for pair in ("OU", "FU"):
        lo, hi = gains["loss"][pair]["simultaneous"]
        need(0 < lo < hi < .01)
    lo, hi = gains["hit"]["OU"]["simultaneous"]
    need(lo < 0 < hi and gains["loss"]["XU"]["simultaneous"][1] < 0)
    need(sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
         == b["sha256"])
    return gains


def contributions(group, size):
    """Recompute unconditional amounts from counts and conditional means."""
    need(group["total"]["count"] == size and not group["unseen"]["context_listed"])
    for category, row in group.items():
        count = row["count"]
        need(type(count) is int and 0 <= count <= size)
        if category in REPEAT:
            need(row["context_listed"] == count * (category in ("both", "context_only"))
                 and row["sketch_listed"] == count * (category in ("both", "sketch_only")))
        if count:
            loss = (row["sketch_nll"] - row["context_nll"]) * count / size
        else:
            need(row["sketch_nll"] is row["context_nll"] is None)
            loss = 0.
        close(row["loss_contribution"], loss)
        delta = row["context_hits"] - row["sketch_hits"]
        need(delta == row["fixed"] - row["regressed"])
        close(row["net_contribution"], delta / size)
    for parent, parts in (("repeated", REPEAT), ("total", ("repeated", "unseen"))):
        for key in ("count", "sketch_hits", "context_hits", "sketch_listed", "context_listed",
                    "fixed", "regressed", "loss_contribution", "net_contribution"):
            close(group[parent][key], math.fsum(group[part][key] for part in parts))


def support(d, levels):
    s = d[GROUPS]
    groups, band = s["groups"], s["bands"]
    need(groups["targets"] == N and set(groups["domains"]) == set(DOMAINS))
    family(band, s["independent"], 40)
    amounts = {}
    for domain in (None, *DOMAINS):
        readers = groups["pooled"] if domain is None else groups["domains"][domain]
        need(set(readers) == set("LSFR"))
        for reader, group in readers.items():
            contributions(group, N if domain is None else N // 4)
            # The older F in these groups is an address control, not the new scorer F.
            for name, side in (("X", "context"), (reader, "sketch")):
                if name in "XSR":
                    level = levels[name] if domain is None else levels[name]["domains"][domain]
                    close(group["total"][side + "_nll"], level["nll"])
                    need(group["total"][side + "_hits"] == level["hits"])
            for metric, field in (("nats", "loss_contribution"), ("fraction", "net_contribution")):
                for part in (*REPEAT, DIFF):
                    value = (group["both"][field] - group["context_only"][field]
                             if part == DIFF else group[part][field])
                    amounts.setdefault((reader, metric, part), {})[domain] = value
    effects = {(e["reader"], e["metric"], e["bucket"]): e for e in band["effects"]}
    need(set(effects) == set(amounts))
    for key, effect in effects.items():
        close(effect["mean"], amounts[key][None])
        for domain in DOMAINS:
            close(effect["domains"][domain], amounts[key][domain])
    need(band["decision"] == dict.fromkeys(("fraction", "nats", "priority"), "scoring"))
    for metric in ("nats", "fraction"):
        for part in ("both", DIFF):
            need(effects["R", metric, part]["simultaneous"][0] > 0)
    for reader in "SR":
        for part in ("both", "context_only"):
            row = groups["pooled"][reader][part]
            prefix = (f"| {reader} | {part.replace('_', ' ')} | {row['count']:,} | "
                      f"{row['sketch_listed']:,} / {row['context_listed']:,} | "
                      f"{row['sketch_nll']:.4f} / {row['context_nll']:.4f} | "
                      f"{row['loss_contribution']:+.6f} |")
            need(prefix in d[COUNTS])
        delta = effects[reader, "nats", DIFF]
        lo, hi = delta["simultaneous"]
        need(f"| {reader} | both minus context only | {delta['mean']:+.6f} | "
             f"[{lo:+.6f}, {hi:+.6f}] |" in d[BANDS])
    return effects["R", "nats", DIFF]


def timing(d):
    """Compare sums of process time for C and X only, after input loading."""
    clocks = d[GROUPS]["clocks"]
    need((clocks["documents"], clocks["targets"], clocks["targets_per_document"]) == (64, N, 256))
    c = clocks["clocks"]["process"]
    pooled = c["all"]
    need(pooled["documents"] == 64 and set(c["domains"]) == set(DOMAINS)
         and set(c["order"]) == {"C_first", "X_first"})
    text = d[TIMING].split("## Process CPU time\n")[-1].split("## Thread CPU time\n")[0]
    for name in "CX":
        total = pooled[name]["total_seconds"]
        need(total > 0)
        for key, count in (("domains", 16), ("order", 32)):
            need(all(r["documents"] == count for r in c[key].values()))
            close(total, math.fsum(r[name]["total_seconds"] for r in c[key].values()))
        row = pooled[name]
        close(row["mean_us_per_token"], total * 1e6 / N)
        need(f"| All | 64 | {name} | {total:.9f} | {row['median_seconds'] * 1e3:.6f} | "
             f"{total * 1e3 / 64:.6f} | {total * 1e6 / N:.6f} |" in text)
    ratio = pooled["X"]["total_seconds"] / pooled["C"]["total_seconds"]
    close(pooled["ratio_of_totals"], ratio)
    need(f"| All | {ratio:.6f} |" in text)
    return pooled


def validate(d):
    alignment(d)
    c = d[RESULT]
    return scorer(c), support(d, c["comparison"]["readers"]), timing(d)


def interval(effect, scale=1, places=6):
    lo, hi = effect["simultaneous"]
    return (f"{scale * effect['mean']:+.{places}f}\\,"
            f"[{scale * lo:+.{places}f}, {scale * hi:+.{places}f}]")


def render(d):
    gains, delta, clocks = validate(d)
    levels = d[RESULT]["comparison"]["readers"]
    loss = gains["loss"]
    rows = []
    for name in ROWS:
        level = levels[name]
        nats = interval(loss[name + "U"])
        pp = interval(gains["hit"][name + "U"], 100, 3)
        rows.append(f"{name} & {level['nll']:.6f} & {level['hits']:,} & "
                    rf"\({nats}\) & \({pp}\) \\")
    group = d[GROUPS]["groups"]["pooled"]["R"]
    both, only = group["both"], group["context_only"]
    values = {
        "ROWS": "\n".join(rows), "LOSS": f"{levels['U']['nll']:.6f}",
        "HITS": f"{levels['U']['hits']:,}", "SO": f"{loss['SO']['mean']:.6f}",
        "SHARE": f"{100 * loss['SO']['mean'] / loss['SU']['mean']:.2f}",
        "EXTRA": str(levels["U"]["hits"] - levels["O"]["hits"]),
        "TRUNCATED": f"{loss['AU']['mean']:.6f}", "TRAINED": f"{loss['OU']['mean']:.6f}",
        "FROZEN": f"{loss['BU']['mean']:.6f}", "REFIT": f"{loss['FU']['mean']:.6f}",
        "BOTH": f"{both['count']:,}", "ONLY": f"{only['count']:,}",
        "SHARED": f"{both['loss_contribution']:.6f}",
        "MISSING": f"{only['loss_contribution']:.6f}", "DELTA": interval(delta),
        "COPY": f"{clocks['C']['mean_us_per_token']:.1f}",
        "CONTEXT": f"{clocks['X']['mean_us_per_token']:,.1f}",
        "RATIO": f"{clocks['ratio_of_totals']:.2f}",
    }
    text = TEMPLATE.read_text()
    for key, value in values.items():
        marker = "@" + key + "@"
        need(text.count(marker) == 1)
        text = text.replace(marker, value)
    return text


def verify():
    need(TEX.read_bytes() == render(load()).encode())


if __name__ == "__main__":
    print(render(load()), end="")
