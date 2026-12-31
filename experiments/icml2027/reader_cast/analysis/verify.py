"""Verify published CPU timing tuples and logical cast counts independently."""

from hashlib import sha256
from pathlib import Path
from statistics import median
import json

ROOT = Path(__file__).resolve().parents[1]
PINS = (
    "bc6ad8c0d580cec51517c9c5cb2d64c707d6e751cfed99324128fb459a100ccb",
    "cd986c6aa4ebec74d2a4708dcd605900695be9c3c41163da05f86d9674949a8b",
)


def require(ok):
    if not ok:
        raise ValueError("unreconciled CPU timing evidence")


def digest(p):
    require(p.is_file() and not p.is_symlink())
    return sha256(p.read_bytes()).hexdigest()


def analyze(x):
    ref = ROOT.parent / "reader_cost/trained-8954.json"
    require(
        digest(ref)
        == x["reference"]
        == "2f203f0a9309a74230a43e5fd72508c0b9b41731d999742c3b01b40d8ff78e0a"
    )
    old = json.loads(ref.read_bytes())
    require(
        x["code"] == {p.name: digest(p) for p in ROOT.glob("*.py")}
        and x["reader_cost"]
        == old["code"]
        == digest(ROOT.parent / "reader_cost/__init__.py")
        and x["design"] == digest(ROOT / "DESIGN.md")
        and x["launcher"] == digest(ROOT.parent / "historical_reader/__init__.py")
        and x["observed"] == old["observed"]["D"]
        and x["fixture"] == old["fixture"]
        and x["checkpoint"] == old["checkpoint"]
        and (
            x["arm"],
            x["step"],
            x["seed"],
            x["device"],
            x["batch"],
            x["threads"],
            x["split"],
        )
        == ("F2", 8954, 42, "cpu", 1, 1, "synthetic")
    )
    rows = {}
    for clock in ("cpu", "wall"):
        values = {"U": [], "R": []}
        for segment, order in zip(x["measured"], ("UR", "RU"), strict=True):
            for trial, choice in zip(segment, order, strict=True):
                require(
                    trial["key"] == choice
                    and trial["signature"] == x["observed"]["signature"]
                )
                a, b, c = trial[clock]
                require(all(type(t) is int and t > 0 for t in (a, b, c)))
                values[choice].append(
                    dict(
                        prefill=a,
                        first=b,
                        next63=c,
                        first_including_prefill=a + b,
                        total=a + b + c,
                    )
                )
        out = {}
        for k in values["U"][0]:
            ratios = [
                a[k] / b[k] for a, b in zip(values["U"], values["R"], strict=True)
            ]
            require(
                x["paired"][clock][k] == dict(U_over_R=ratios, median=median(ratios))
            )
            out[k] = (
                median(t[k] for t in values["U"]) / 1e9,
                median(t[k] for t in values["R"]) / 1e9,
                median(ratios),
            )
        rows[clock] = out
    for name, keys in (("phase", "UR"), ("cast", "UTR")):
        require(set(x[name]) == set(keys))
        for obs in x[name].values():
            require(
                set(obs["steps"])
                == set(obs["totals"])
                == {"vocabulary", "denoiser", "other"}
            )
            for phase, counts in obs["steps"].items():
                require(
                    set(counts)
                    == (
                        {"cpu_ns", "wall_ns"}
                        if name == "phase"
                        else {"bytes", "copies", "tied", "cpu_ns"}
                    )
                )
                for k, vs in counts.items():
                    require(
                        len(vs) == 64
                        and all(type(v) is int and v >= 0 for v in vs)
                        and sum(vs) == obs["totals"][phase][k]
                    )
    casts = x["cast"]
    for key in "UTR":
        require(
            casts[key]["steps"]["vocabulary"]["tied"]
            == ([1] * 64 if key != "R" else [1] + [0] * 63)
        )
    return rows


def render():
    print("# Reuse of BF16 weights on the trained F2 reader")
    print()
    print(
        "Each row gives medians across two clean pairs in one process. "
        "The ratio is the median of the two uncached / cached quotients. "
        "First includes prefill. Total includes 64 forced decisions."
    )
    print()
    print(
        "| Process | Clock | First uncached / cached (s) | Next 63 ratio | Total uncached / cached (s) | Total ratio |"
    )
    print("|---|---|---:|---:|---:|---:|")
    counts = []
    for name, pin in zip(("primary", "repeat"), PINS, strict=True):
        p = ROOT / "evidence" / (name + ".json")
        require(digest(p) == pin)
        x = json.loads(p.read_bytes())
        clocks = analyze(x)
        for clock, row in clocks.items():
            a, b, _ = row["first_including_prefill"]
            u, r, ratio = row["total"]
            print(
                f"| [{name}](evidence/{name}.json) | {clock} | {a:.3f} / {b:.3f} | {row['next63'][2]:.3f}× | {u:.3f} / {r:.3f} | {ratio:.3f}× |"
            )
        counts.append(
            (
                {
                    key: sum(z["bytes"] for z in v["totals"].values())
                    for key, v in x["cast"].items()
                },
                x["cast"]["R"]["retained"],
            )
        )
    require(counts[0] == counts[1])
    copies, extra = counts[0]
    print()
    print(
        "Logical BF16 conversion output during emission was "
        f"{copies['U']/2**30:.3f} GiB uncached, {copies['T']/2**30:.3f} GiB "
        f"with native caching and {copies['R']/2**30:.3f} GiB with request caching. "
        f"The last retained {extra['views']} copies totaling {extra['bytes']/2**20:.2f} MiB. "
        "These are instrumented counts. The clean timings exclude tracing. "
        "The native cache had no clean timing arm in this study."
    )


if __name__ == "__main__":
    render()
