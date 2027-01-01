"""Render fixed D2 work, plus conditional timing requirements for this geometry."""

from argparse import ArgumentParser
from hashlib import sha256
import gc
import json
from math import isfinite
from pathlib import Path

from diagnostic_summary import REQUIRED, load, validate_timing
from unit_summary import verify
from . import CUTS, PER_RANK, POSITIONS, SEGMENT, conversions, decoder, totals, vocabulary, work

ROOT = Path(__file__).resolve().parents[1]
PRIOR = "dd54fa977dadf42b482b023229ac7e6f7b38266b54a1e79a32b147ec64de4bf0"
UNITS = "46e0b309ae42b939f6661fe7c81c55f486725fced4248f8343c297054acfd628"
MARKERS = (REQUIRED, 169454)


def timing(path, digest):
    summary = load(path, digest)
    try:
        validate_timing(summary)
    finally:
        # Drop cycles from the two recursive block-bootstrap enumerations
        # before validating another trace in the same low-memory process.
        gc.collect()
    if not summary["usable_for_feasibility"]:
        raise ValueError("unusable timing summary")
    return summary


def isolated():
    raw = (ROOT / "unit_summary/result.json").read_bytes()
    if sha256(raw).hexdigest() != UNITS:
        raise ValueError("changed unit evidence")
    observed = verify(json.loads(raw))

    def delta(name, a, b):
        d = observed[name]["all"]
        return (d[a]["wall_ns"] - d[b]["wall_ns"]) / d["calls_per_path"] / 1e9

    return delta("decoder", "eager", "graph"), delta("vocabulary", "native", "scratch")


def hurdle(seconds, target):
    """Critical seconds to remove at unchanged work. A met target has zero shortfall."""
    if (type(seconds) not in (float, int) or not isfinite(seconds) or seconds <= 0
            or type(target) is not int or target not in MARKERS):
        raise ValueError("positive seconds and a registered marker required")
    allowed = POSITIONS / target
    gap = max(0., seconds - allowed)
    return allowed, gap, gap / seconds


def inventory():
    costs = totals()
    total = sum(map(sum, costs.values()))
    mixed = sum(map(sum, work(1, 1).values()))
    plain = sum(map(sum, work(2, 0).values()))
    dec = sum(sum(row) for k, row in costs.items() if k.startswith("Decoder"))
    empty = 4*(CUTS-1)
    lines = [
        "# D2 after decoder replay at 131,072 positions", "",
        "One generated update spans 16 rows on eight H100s. The 64 segments per rank each "
        "have **two decoder forwards**. The checkpoint revisit returns the saved output, "
        "then the gradient graph recalculates the decoder. The earlier state_device path "
        "already skipped inner and outer replay. The counted matrix work is unchanged.", "",
        "## Global matrix PFLOPs per update", "",
        "| Component | First pass | Repeated forward | Derivative | Total | Share |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, terms in costs.items():
        numbers = " | ".join(f"{x/1e15:.6f}" for x in (*terms, sum(terms)))
        lines.append(f"| {name} | {numbers} | {sum(terms)/total:.2%} |")
    lines += [
        "", f"Total **{total/1e15:.6f} PFLOPs**. Decoder layers account for {dec/total:.2%}. "
        f"Four two-plain ranks each have {plain/1e15:.6f} PFLOPs. Four mixed ranks each have "
        f"{mixed/1e15:.6f} PFLOPs. Every rank still evaluates 64 frozen encoder cuts, "
        f"{64*20:,} clean layer calls, 64 initial graphs and 64 derivative graphs.", "",
        f"The {empty} linked segments without a CE target still receive state supervision. "
        f"Even eliminating all their decoder rematerializations and derivatives would remove "
        f"{3*dec*empty*SEGMENT/(4*POSITIONS*total):.2%} of global matrix work and none on "
        "two-plain ranks. This hypothetical deletion would need independent gradient checks.", "",
        "## Logical payload per rank per update", "",
        "| Decoder boundary | Calls | Destination GiB |", "|---|---:|---:|",
    ]
    for name, (calls, size) in decoder().items():
        lines.append(f"| {name} | {calls:,} | {size/2**30:.3f} |")
    lines += [
        "", "One row retains 320 MiB of hidden outputs plus 32 mass scalars. "
        "Gradients returned to autograd have fresh storage because the next replay overwrites "
        "graph outputs. These counts exclude allocation fills, graph-pool storage and DDP.", "",
        "| Rank | Active / empty tiles per pass | CE visits | FP32 logits GiB, two passes | "
        "Padded FP32 table gradients GiB |", "|---|---:|---:|---:|---:|",
    ]
    for mixed, name in ((False, "Two plain"), (True, "Mixed")):
        v = vocabulary(mixed)
        lines.append(f"| {name} | {v['active']:,} / {v['empty']} | {v['visits']:,} | "
                     f"{v['logits']/2**30:.3f} | {v['table_grad']/2**30:.3f} |")
    lines += [
        "", "The BF16 vocabulary table prefix is already cast once per row. "
        "Every nonempty tile retains a distinct FP32 table derivative. The linked final "
        "tile has only 64 labels but produces the whole table gradient.", "",
        "## Potential projection reuse", "",
        "| Stack | Weight casts now | Once per row | FP32 read GiB avoided | "
        "BF16 write GiB avoided | BF16 cache MiB |", "|---|---:|---:|---:|---:|---:|",
    ]
    for name, x in conversions().items():
        lines.append(f"| {name} | {x['old']:,} | {x['cached']:,} | {x['read']/2**30:.3f} | "
                     f"{x['write']/2**30:.3f} | {x['live']/2**20:.3f} |")
    return lines + ["", "Assume one uncached conversion per projection use. Reuse leaves "
                    "matrix FLOPs unchanged. All bytes describe tensor sizes, independent of "
                    "measured device traffic, cache hits or peak live memory."]


def render(path=None, digest=None):
    if (path is None) != (digest is None):
        raise ValueError("incomplete replay evidence")
    prior = timing(ROOT / "stable_device/timing.json", PRIOR)
    decoder_delta, scratch_delta = isolated()
    control = prior["rates"]["synchronized"]["seconds"]/100
    nominal = PER_RANK*decoder_delta
    lines = inventory() + [
        "", "## Synchronized time requirements", "",
        f"The [prior integrated control](../stable_device/TABLES.md) took {control:.6f} s/update. "
        f"The [isolated decoder](../unit_summary/TABLES.md) saved {decoder_delta*1000:.3f} ms "
        f"per call. Scaling that contrast to 64 calls gives a reference of {nominal:.6f} s. "
        f"The separate vocabulary scratch change saved {scratch_delta*1000:.3f} ms per "
        "ordinary segment in isolation. These contrasts cannot be added.", "",
        "| Reference positions/s | Allowed s/update | Saving from control, s | "
        "Fraction of isolated decoder contrast required |", "|---:|---:|---:|---:|",
    ]
    for target in MARKERS:
        limit, g, _ = hurdle(control, target)
        lines.append(f"| {target:,} | {limit:.6f} | {g:.6f} | {g/nominal:.2%} |")
    if path is None:
        lines += ["", "**No integrated replay timing supplied.** The next table uses the "
                  "earlier control solely for calibration."]
        sampled = prior
    else:
        if not digest or digest == PRIOR:
            raise ValueError("distinct replay evidence required")
        sampled = timing(path, digest)
        if sampled == prior:
            raise ValueError("relabelled prior timing")
        lines += ["", f"Supplied replay timing SHA-256 `{digest}`. "
                  "The next table uses its measured synchronized clock."]
    seconds = sampled["rates"]["synchronized"]["seconds"]/100
    teacher = sampled["warmup_sections"]["sensitivity"]["scenarios"]["targets"]
    half, zero = (teacher[k]["saved_fraction"] for k in ("half", "zero"))
    lines += [
        "", f"At {POSITIONS/seconds:,.1f} positions/s, the clock averages {seconds:.6f} s/update. "
        f"Halving the teacher sections in warmup 9–16 would save {half:.2%} of warmup time. "
        f"Deleting those sections would save {zero:.2%}, holding all other times fixed and "
        "reselecting the slowest rank after each change.", "",
        "| Reference | Remaining s/update | Time reduction | ms/teacher cut (62) | "
        "ms/decoder segment (64) |", "|---:|---:|---:|---:|---:|",
    ]
    for target in MARKERS:
        _, g, share = hurdle(seconds, target)
        lines.append(f"| {target:,} | {g:.6f} | {share:.2%} | {1000*g/(PER_RANK-2):.3f} | "
                     f"{1000*g/PER_RANK:.3f} |")
    lines += [
        "", "The last two columns divide the same remaining gap by separate call counts. "
        "Each is a per-call hurdle if that change alone supplies every critical second. "
        "Warmup sensitivity excludes changes to overlap and cannot bound sustained savings. "
        "The 131,558 marker assumes four equal-rate students at 131K with zero overhead. "
        "The 169,454 marker assumes one uniform rate across the two middle widths. "
        "Neither establishes feasibility, language quality or training credit.",
        "", "[Derivation, implementation priorities and checks](README.md)",
    ]
    return "\n".join(lines)


def main():
    parser = ArgumentParser(allow_abbrev=False, description=__doc__)
    parser.add_argument("--timing", type=Path)
    parser.add_argument("--sha256")
    a = parser.parse_args()
    if (a.timing is None) != (a.sha256 is None):
        parser.error("provide both the replay timing envelope and its file digest")
    print(render(a.timing, a.sha256))


if __name__ == "__main__":
    main()
