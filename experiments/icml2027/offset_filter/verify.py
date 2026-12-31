"""Validate the pinned aggregate and render the complete predeclared contrasts."""

from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path


HERE = Path(__file__).resolve().parent
PIN = "c19a71ff3d7970b93d806730c06c8f989518dfc9fc96db1bc161b5f517ebd5a2"
SIMPLE = ("fixed", "posterior", "strength")
EQUAL = ("uniform", "newest")
CONTROLS = SIMPLE + EQUAL
DOMAINS = ("english", "chinese", "math", "qa")


def require(ok):
    if not ok:
        raise ValueError("offset evidence mismatch")


def same(a, b):
    require(isclose(a, b, abs_tol=1e-12, rel_tol=0))


def verify_summary(x):
    require(
        len(x["ci95"]) == 2
        and all(map(isfinite, x["ci95"]))
        and x["ci95"][0] <= x["ci95"][1]
    )
    require(set(x["by_domain"]) == set(x["omit_one_domain"]) == set(DOMAINS))
    require(sum(x[k] for k in ("positive", "negative", "ties")) == 236)
    domains = x["by_domain"]
    same(x["mean"], sum(domains.values()) / 4)
    for d in DOMAINS:
        same(x["omit_one_domain"][d], sum(v for k, v in domains.items() if k != d) / 3)


def verify(data):
    require(
        (
            data["step"],
            data["split"],
            data["seed"],
            data["draws"],
            data["direct_scans"],
            data["documents"],
            data["targets"],
        )
        == (8834, "development", 42, 10000, 944, 236, 60416)
    )
    require(data["domains"] == list(DOMAINS) and set(data["readers"]) == {"F1", "F2"})
    for reader in data["readers"].values():
        for w in ("4096", "16384"):
            panel = reader[w]
            events = panel["events"]
            for k, v in events["all"].items():
                require(v == sum(events[d][k] for d in DOMAINS))
            for name, e in events.items():
                require(e["targets"] == (60416 if name == "all" else 15104))
                require(
                    0
                    <= e["carry_split"]
                    <= min(e["split"], e["active"])
                    <= max(e["split"], e["active"])
                    <= e["targets"]
                )
                for k in EQUAL:
                    n = e["changed_" + k]
                    require(
                        0 <= e[k + "_observed_nll_changed"] <= n <= e["carry_split"]
                    )
                    require(0 <= e[k + "_documents"] <= min(n, e["targets"] // 256))
            panel = panel["results"]
            for row in panel.values():
                verify_summary(row)
            for k in CONTROLS:
                key = "vs_" + k
                delta = panel[key + "_all"]
                same(delta["mean"], panel[k]["mean"] - panel["offset"]["mean"])
                same(
                    delta["mean"],
                    (panel[key + "_first"]["mean"] + 31 * panel[key + "_later"]["mean"])
                    / 32,
                )
                for d in DOMAINS:
                    same(
                        delta["by_domain"][d],
                        panel[k]["by_domain"][d] - panel["offset"]["by_domain"][d],
                    )
                if k in EQUAL:
                    require(
                        delta["positive"] + delta["negative"]
                        <= events["all"][k + "_documents"]
                    )
        short, long = [reader[w]["results"] for w in ("4096", "16384")]
        for k, x in reader["extra"].items():
            verify_summary(x)
            same(
                x["mean"],
                (
                    long[k]["mean"] - short[k]["mean"]
                    if k.startswith("vs_")
                    else short["offset"]["mean"] - long["offset"]["mean"]
                ),
            )
    x = data["readers"]["F2"]["16384"]["results"]
    p, q = [
        all(x["vs_" + k + "_all"]["ci95"][0] > 0 for k in keys)
        for keys in (SIMPLE, EQUAL)
    ]
    require(
        data["decision"]
        == dict(advance=p and q, positive_over_simple=p, positive_over_both_controls=q)
    )


def interval(record):
    a, b = record["ci95"]
    return f'{record["mean"]:+.6f} [{a:+.6f}, {b:+.6f}]'


def table(data):
    out = [
        "# Does tracking individual sources help?",
        "",
        "Control loss minus offset loss in nats per target. Positive values favor tracking. Brackets give 95% paired intervals. The document sign counts use a tolerance of 1e−12. The domain range uses four estimates, each omitting one domain. First means the first token of each 32-token block.",
        "",
        "The F2 16K decision is **"
        + ("advance" if data["decision"]["advance"] else "hold")
        + "**. [Design](DESIGN.md) · [Machine-readable results](paired-8834.json)",
    ]
    for a in ("F2", "F1"):
        reader = data["readers"][a]
        for width in ("16384", "4096"):
            panel = reader[width]
            r = panel["results"]
            out += [
                "",
                f"## {a} · {int(width):,} index positions",
                "",
                f'Offset NLL is {r["offset"]["mean"]:.6f}. Both index widths use the same 16K neural inputs.',
                "",
                "| Control | All slots | First | Later | + / − / tied documents | Omit one domain |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for k in CONTROLS:
                full, first, later = [
                    r[f"vs_{k}_{s}"] for s in ("all", "first", "later")
                ]
                v = full["omit_one_domain"].values()
                out += [
                    f'| {k} | {interval(full)} | {interval(first)} | {interval(later)} | {full["positive"]} / {full["negative"]} / {full["ties"]} | {min(v):+.6f} to {max(v):+.6f} |'
                ]
            e = panel["events"]["all"]
            out += [
                "",
                f'Of {e["targets"]:,} predictions, {e["active"]:,} carried positive mass, {e["split"]:,} had distinct tied successors and {e["carry_split"]:,} had both.',
            ]
            for k in EQUAL:
                out += [
                    f'Against {k}, {e["changed_"+k]:,} pooled distributions changed across {e[k+"_documents"]} documents. The observed loss changed on {e[k+"_observed_nll_changed"]} targets by more than 1e−12.'
                ]
        extra = reader["extra"]
        out += [
            "",
            f"### {a} · Increasing index length",
            "",
            f'Offset NLL at 4K minus 16K was {interval(extra["offset_4k_minus_16k"])}.',
            "",
            "| Control | Additional 16K advantage over 4K for offset vs control |",
            "|---|---:|",
        ]
        for k in CONTROLS:
            out.append(f'| {k} | {interval(extra[f"vs_{k}_all"])} |')
    return "\n".join(out)


def main():
    payload = (HERE / "paired-8834.json").read_bytes()
    require(sha256(payload).hexdigest() == PIN)
    data = json.loads(payload)
    for key, path in [
        ("protocol", "DESIGN.md"),
        ("scorer", "__init__.py"),
        ("program", "run.py"),
        ("reference", "../suffix_transfer/paired-8834.json"),
    ]:
        require(sha256((HERE / path).read_bytes()).hexdigest() == data[key])
    verify(data)
    print(table(data))


if __name__ == "__main__":
    main()
