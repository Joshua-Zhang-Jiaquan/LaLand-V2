"""Verify the public language and retrieval summaries against the saved boundaries."""

from pathlib import Path
from hashlib import sha256
from math import fsum, isfinite, isclose
import json

HERE = Path(__file__).resolve().parent
ARMS = ("F1", "F2", "H1", "H2")
PAIRS = (("F2", "F1"), ("H2", "H1"), ("H1", "F2"))
STEPS = (8954, 10882, 11002, 11394, 11514, 11650, 11770, 11778)
PINS = {
    8954: "265930be031514f44965585f6d3216d227d5397de3d0b21a4828a59b27101d98",
    10882: "882a984de2fc6696a8843069dd297de698118502b0f54d4d7fc57c9193798982",
    11002: "fa153f380c599bfdc27bcc1835cba314aa2ba4b26fd36f8dacfd6100121f3758",
    11394: "c07a29af468f57ca3de0861af3787707e243c222e4fef5fadcfb36527086c48e",
    11514: "d8b45e41034718560142950b49c163f1c5a444960cdfc4d4b29e2a9bd7f5a422",
    11650: "bccae1c3e62ae44229bd33242ddede11cd3189c2d91ede39fc4cd58f38e69144",
    11770: "0fcc504378a5f78e7cbe9026dab3bf2902cca61b0fb642828146a6b90b3243ac",
    11778: "c857979a45f67b4481f128c1c52814d31277ed89f51447bf7937975bd0d67776",
}


def require(ok):
    if not ok:
        raise ValueError("inconsistent public window evidence")


def close(x, y):
    require(isclose(x, y, abs_tol=2e-12, rel_tol=1e-12))


def language(panel, ordinary, width):
    labels = {"english", "chinese"}
    if ordinary:
        labels.update(("math", "qa"))
    require(panel["documents"] == (256 if ordinary else 40))
    require(panel["suffix"] == 256 and panel["cap"] == (16384 if ordinary else width))
    m = panel["metrics"]["nll"]
    for row in m.values():
        require(set(row["by_domain"]) == labels)
        low, high = row["ci95"]
        require(isfinite(low) and isfinite(high) and low <= high)
        close(row["mean"], fsum(row["by_domain"].values()) / len(labels))
    for d in labels:

        def val(key):
            return m[key]["by_domain"][d]

        for a in ARMS:
            require(val(a + "_4k") > 0 and val(a + "_full") > 0)
            close(val(a + "_gain"), val(a + "_4k") - val(a + "_full"))
        for left, right in PAIRS:
            for end in ("_full", "_4k", "_gain"):
                sign = 1 if end == "_gain" else -1
                close(
                    val(left + "_vs_" + right + end),
                    sign * (val(left + end) - val(right + end)),
                )
    return m


def retrieval(r, width):
    for lang, n in (("english", 20), ("chinese", 20), ("all", 40)):
        c = r[lang]
        require(c["n"] == n and 0 < c["min_gap"] < width)
        require(c["net"] == c["exact"] - c["removed"])
        for key, v in c.items():
            require(type(v) is int)
            if key not in ("min_gap", "net"):
                require(0 <= v <= n)
            if lang == "all":
                parts = [r[d][key] for d in ("english", "chinese")]
                require(v == (min(parts) if key == "min_gap" else sum(parts)))
        require(c["hit"] <= c["shortlist_hit"] <= c["candidate_hit"])
    return r["all"]


def format_score(row):
    return f"{row['mean']:+.5f} [{row['ci95'][0]:+.5f}, {row['ci95'][1]:+.5f}]"


def report():
    require(tuple(PINS) == STEPS[: len(PINS)])
    linked = {}

    def track(key, value):
        require(linked.setdefault(key, value) == value)

    lines = [
        "# Language prediction and fact revision at the same checkpoint",
        "",
        "Each row uses 40 bilingual constructed histories, 256 ordinary histories capped at 16K and 40 separately injected facts. The 4K and longer inputs predict the same 256 tokens. Positive differences favor the longer input. Loss is in nats per target. Brackets give pointwise 95% paired intervals.",
        "",
        "| Step | Reader | Long width | Long loss | 4K minus long | Ordinary 16K loss | 4K minus 16K | Exact / removed | Latest / stale |",
        "|---:|---|---:|---:|---|---:|---|---:|---:|",
    ]
    for step, pin in PINS.items():
        raw = (HERE / f"evidence/windows-{step}.json").read_bytes()
        require(sha256(raw).hexdigest() == pin)
        data = json.loads(raw)
        width = 65536 << (STEPS.index(step) // 2)
        require(data["cap"] == width and data["step"] == step and data["seed"] == 42)
        require(set(data["readers"]) == set(ARMS) and data["split"] == "development")
        for key in ("implementation", "ticket", "version"):
            track(key, data[key])
        v = data["results"]
        require(v["draws"] == 10000 and v["seed"] == 42)
        for p in ("ordinary", "constructed"):
            track(p, v[p]["targets"])
        track("ordinary cases", v["ordinary"]["cases"])
        track(width, (v["constructed"]["cases"], v["injected"]["cases"]))
        require(v["injected"]["cap"] == width)
        ordinary = language(v["ordinary"], True, width)
        constructed = language(v["constructed"], False, width)
        for a in ARMS:
            meta = data["readers"][a]
            track(("corpus", step), meta["corpus"])
            b = json.loads(
                (
                    HERE.parent / "boundary_snapshot/evidence" / f"{a}-{step}.json"
                ).read_bytes()
            )
            require(b["step"] == step and b["arm"] == a and b["width"] == width)
            require(b["seed"] == 42 and data["positions"] == b["positions"])
            require(
                meta["checkpoint"] == b["checkpoint"]
                and meta["reported_gate"] is b["reported_gate"]
            )
            close(ordinary[a + "_full"]["mean"], b["development_nll"])
            c = retrieval(v["injected"]["arms"][a], width)
            lines.append(
                f"| [{step:,}](evidence/windows-{step}.json) | {a} | {width:,} | "
                f"{constructed[a+'_full']['mean']:.5f} | {format_score(constructed[a+'_gain'])} | "
                f"{ordinary[a+'_full']['mean']:.5f} | {format_score(ordinary[a+'_gain'])} | "
                f"{c['exact']} / {c['removed']} | {c['latest']} / {c['stale']} |"
            )
    lines += [
        "",
        "Exact / removed gives the number of correct responses with the original fact and after removal. Latest / stale counts responses after adding a later value for the same key. A response can match neither. These probes measure different abilities from next-token prediction.",
        "",
        "All observations reuse the same seed and suffixes. Across widths the prefix and retrieval distances can change. The [paired design](DESIGN.md) describes the private bootstrap. The public script verifies identities and means. It cannot regenerate intervals from aggregates.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(report(), end="")
