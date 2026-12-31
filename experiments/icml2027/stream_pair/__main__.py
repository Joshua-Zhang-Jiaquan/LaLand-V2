"""Print an aggregate-only, generated CPU report. No files are read or written by the study."""

import json
import os

import torch

from data import check
from row_replay.compare import metrics
from stream_cast.replay import exact

from . import study as s


def distance(a, b):
    m = metrics(a, b)
    return {
        k: m[k] for k in ("elements", "different_elements", "max_absolute", "relative_l2", "exact")
    }


def signed(a, b):
    d = b.double() - a.double()
    return dict(
        positive=int((d > 0).sum()),
        negative=int((d < 0).sum()),
        mean=float(d.mean()),
        max_absolute=float(d.abs().max()),
    )


def verify(before, after):
    check(
        (before.initial, before.slots, before.lr) == (after.initial, after.slots, after.lr),
        "different inputs, weights or LR",
    )


def compare(ref, new):
    verify(ref, new)
    masks = (new.pages != ref.pages).any(-1)
    global_errors = {k: distance(v, new.arrays[k]) for k, v in ref.arrays.items()}
    local = {}
    for name, ranks in (
        ("plain_linked", (0, 1)),
        ("plain_plain", (2, 3, 4, 5)),
        ("linked_plain", (6, 7)),
    ):

        def subset(x):
            return {f"{r}/{k}": v for r in ranks for k, v in x.local[r].items()}

        local[name] = distance(subset(ref), subset(new))
    rows = {}
    for label, slots, scale in (
        ("plain", [j for j in range(16) if j not in s.LINKED], s.WIDTH),
        ("linked", list(s.LINKED), 7),
    ):
        a, b = ref.scores[slots].double(), new.scores[slots].double()
        rows[label] = dict(
            ce_per_target=signed(a[:, 0] / scale, b[:, 0] / scale), aux=signed(a[:, 2], b[:, 2])
        )
    scores = distance({"row": ref.scores}, {"row": new.scores})
    stats = distance({"stat": ref.stats}, {"stat": new.stats})
    identical = (
        not masks.any().item()
        and scores["exact"]
        and stats["exact"]
        and all(v["exact"] for v in (*global_errors.values(), *local.values()))
        and ref.norm == new.norm
        and ref.final == new.final
    )
    return dict(
        identical=identical,
        changed_route_pairs=int(masks.sum()),
        work=new.work,
        rows=rows,
        row_statistics=scores,
        global_statistics=stats,
        local_gradient=local,
        norm=new.norm,
        **global_errors,
    )


def tail(case, arm, ref, split):
    def subset(local):
        return {f"{r}/{k}": v for r in (6, 7) for k, v in local[r].items()}

    before = subset(ref.local)
    cut = s.cut_control(case, arm, ref, split)
    other = {
        key for key in before if key.split("/")[1] not in ("table.weight", "projection.weight")
    }
    return dict(
        split_except_vocabulary=distance(
            {k: before[k] for k in other},
            {k: v for k, v in subset(split.local).items() if k in other},
        ),
        **{label: distance(before, subset(values)) for label, values in cut.items()},
    )


def measure(case, arm):
    baseline = s.run(case, arm, "native")
    ref = s.run(case, arm, "serial")
    verify(baseline, ref)
    for key in ("final", "local", "scores", "stats", "norm", "arrays"):
        exact(getattr(baseline, key), getattr(ref, key), "uninstrumented serial control " + key)
    del baseline
    paired = s.run(case, arm, "paired")
    split = s.run(case, arm, "split")
    exact((paired.pages, paired.scores), (split.pages, split.scores), "same paired forward")
    return dict(
        serial_control_exact=True,
        partner_controls=s.isolation(case, arm),
        lr=ref.lr,
        serial=dict(norm=ref.norm, work=ref.work),
        paired=compare(ref, paired),
        split=compare(ref, split),
        tail_control=tail(case, arm, ref, split),
        paired_vs_split_gradient=distance(split.arrays["gradient"], paired.arrays["gradient"]),
    )


def main():
    check(
        torch.get_num_threads() == 1
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and torch.get_default_device().type == "cpu"
        and not torch.cuda.is_initialized(),
        "CPU only",
    )
    case = s.generated()
    before = case.target.clone()
    arms = {arm: measure(case, arm) for arm in s.ARMS}
    exact(before, case.target, "frozen teacher targets")
    result = dict(
        scope="generated CPU BF16 single-process",
        hardware_eligible=False,
        torch=str(torch.__version__),
        positions=s.WIDTH,
        segment=s.SEGMENT,
        group=s.GROUP,
        seed=42,
        lr_and_seed_step=s.STEP,
        optimizer_step=1,
        simulated_ranks=s.WORLD,
        signed="treatment minus serial",
        arms=arms,
    )
    print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
