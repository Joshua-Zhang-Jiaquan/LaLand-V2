"""Render the proposed student's arithmetic at the exact diagnostic shape."""
from . import ARMS, cell_cost, update


def render():
    rows = {(a, n): update(a, n) for a in ARMS for n in (False, True)}
    for n in (False, True):
        for k in ("1", "2"):
            if rows["D"+k, n] != rows["P"+k, n]:
                raise ValueError("different matrix shapes for matched students")
    cell = cell_cost()
    a = rows["D2", False]
    b = rows["D1", False]
    native = rows["D2", True]
    gain = 1 - a["total"]/native["total"]
    extra = a["total"]/b["total"] - 1
    lines = [
        "# What does another predictive state transition cost?", "",
        "The table estimates dense matrix work in the [generated 131K update](../generated_step/ROWS.md). "
        "Only D2 is proposed for the numerical and timing studies. Counts are in **PFLOPs per "
        "global update** across eight H100s, with two FLOPs per multiply-accumulate. The "
        "derivative column excludes repeated forwards. The final two columns describe one rank.",
        "", "| Steps | Path | Teacher | Student forward | Derivative | Segment replay | "
        "Inner replay | Outer replay | Total | Two plain | One of each |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for step in (1, 2):
        for mode, label in ((True, "Native"), (False, "Candidate")):
            r = rows["D"+str(step), mode]
            values = [*r["phases"].values(), r["total"], r["two_plain"], r["mixed"]]
            lines.append(f"| {step} | {label} | " + " | ".join(f"{x/1e15:.6f}" for x in values) + " |")
    lines += [
        "", f"A second invocation adds {cell['forward_per_position']:,} student matrix FLOPs "
        f"per position and {cell['clock_per_segment']:,} per 4,096-position segment in forward. "
        f"It shares all {cell['weights']:,} projection weights and the existing normalization "
        f"parameters. For this update the incremental matrix work is **{extra:.3%}** of the "
        "one-step candidate with its teacher included.",
        "", f"For D2, removing two levels of recomputation reduces modeled matrix work by "
        f"**{gain:.2%}**. The teacher accounts for {a['phases']['teacher']/a['total']:.2%} "
        "of the candidate total. Four ranks process two plain rows each. The other four "
        f"process one of each kind and have {1-a['mixed']/a['two_plain']:.2%} less modeled work.",
        "", "The deterministic and DDIM variants use the same matrix shapes at a fixed step "
        "count. Nonlinear operations, Gaussian initialization, index work, memory traffic, "
        "synchronization and launch overhead can change their relative speeds. "
        "These estimates cannot establish hardware throughput or cost to reach a given loss.",
        "", "[Derivation and checks](README.md)",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(render())
