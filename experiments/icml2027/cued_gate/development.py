"""Direct paired scores for the suffix and long-key rules on the same clean writer."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

import torch

from contiguous_gate import development as first, effects
from data import check, sha
from distant_sums import custody
from distant_sums.reader import load
from evaluation.long_context import digest
from remote_cues import __main__ as parent, intervention

from . import VERSION, lookup, reader


def signature():
    here = Path(__file__).parent
    return digest(
        [
            first.signature(),
            *[
                sha(f)
                for f in (
                    __file__,
                    here / "DESIGN.md",
                    here / "__init__.py",
                    lookup.__file__,
                    reader.__file__,
                )
            ],
        ]
    )


def classify(x, pair):
    """Reference implementation independent of the cached 16 by 15 matrix."""
    size = x.size(1)
    check(
        x.shape == (1, size)
        and size > 4096
        and size % 256 == 0
        and pair.shape == (1, 8, 2),
        "unexpected panel width",
    )
    groups = intervention.buckets(x, pair, 4096, 256)
    starts = torch.arange(size - 256, size, 32, device=x.device)
    windows = x[0, starts[:, None] - torch.arange(16, 0, -1, device=x.device)]
    pages = x.view(-1, 16)[pair]
    long_support = (
        (
            windows.unfold(-1, 8, 1)[None, :, None, :, None, :]
            == pages[..., :-1].unfold(-1, 8, 1)[:, :, :, None, :, :]
        )
        .all(-1)
        .any(-1)
        .any(-1)
    )
    long_match = (long_support & (pair < (size - 4096) // 16)).any(-1)
    return groups, long_match


def project(row, long_match):
    """Only the long matches that would have been redirected can change scores."""
    effects.validate(row)
    check(
        type(long_match) is list
        and len(long_match) == 8
        and all(type(v) is bool for v in long_match),
        "invalid long cues",
    )
    updated = deepcopy(row)
    for j, matched in enumerate(long_match):
        if matched:
            check(row["group"][j] != 0, "cue on a local-only read")
            if row["group"][j] == 2:
                updated["group"][j] = 1
                updated["redirected"][j] = False
                for key in ("first", "mean"):
                    updated[key][j][2] = list(row[key][j][1])
    effects.validate(updated)
    return updated


def check_readout(ref, values):
    for label, scores in (
        ("first", values[:, 0].double()),
        ("mean", values.double().mean(1)),
    ):
        check(
            torch.equal(scores, torch.tensor(ref[label], dtype=torch.float64)[:, 2]),
            "readout changed at fixed address",
        )


@torch.inference_mode()
def document(m, suffix, cued, x, prior=None):
    check(
        not cued.training
        and cued.cfg.address_policy == VERSION
        and m.cfg.max_seq >= x.size(1),
        "different candidate",
    )
    state = m.commit(x[:, :-256])
    baseline = first.document(m, suffix, x, prior, state=state)
    labels = x[:, -256:].view(1, 8, 32)
    angles = cued.rotation(labels, x.size(1) - 256)
    diag = {}
    plan, bank, pair, _, _ = cued.prepare(
        labels, angles, False, False, state, diagnostics=diag
    )
    group, extended = classify(x, diag["native_pair"])
    hidden, _, mass = cued.denoise(labels, labels.new_ones((1, 8)), angles, plan, bank)
    veto = (group == 2) & ~extended
    check(
        torch.isfinite(mass).all()
        and group[0].tolist() == baseline["group"]
        and torch.equal(diag["suffix_match"], group == 1)
        and torch.equal(diag["long_match"], extended)
        and torch.equal(diag["remote_match"], (group == 1) | extended)
        and torch.equal(diag["redirected"], veto)
        and torch.equal(
            pair, torch.where(veto[..., None], diag["local_pair"], diag["native_pair"])
        ),
        "independent address check failed",
    )
    values = intervention.losses(cued, hidden, bank, labels, torch.ones_like(veto))
    long_match = extended[0].tolist()
    updated = project(baseline, long_match)
    check_readout(updated, values)
    return dict(suffix=baseline, long_match=long_match, cued=updated)


def verify(row, prior=None):
    check(
        set(row) == {"suffix", "cued", "long_match"}
        and (prior is None or row["suffix"] == prior)
        and project(row["suffix"], row["long_match"]) == row["cued"],
        "incompatible interventions",
    )


def comparison(record):
    """Use the ordinary paired-document estimator for suffix loss minus cued loss."""
    verify(record)
    a, b = record["suffix"], record["cued"]
    different = [x != y for x, y in zip(a["group"], b["group"], strict=True)]
    mixed = dict(group=[2 * int(v) for v in different], redirected=different)
    for field in ("mean", "first"):
        mixed[field] = [
            [ra[0], ra[2], rb[2]] for ra, rb in zip(a[field], b[field], strict=True)
        ]
    effects.validate(mixed)
    return mixed


def summarize(rows):
    contrasts = effects.summarize([comparison(row) for row in rows])
    control = effects.summarize([r["suffix"] for r in rows])
    result = effects.summarize([r["cued"] for r in rows])
    check(
        control["redirected"] - result["redirected"] == contrasts["redirected"]
        and control["local"] == result["local"],
        "different cohorts",
    )
    change = {}
    for name, values in contrasts["effects"].items():
        change[name] = {
            key: values[source]
            for key, source in (
                ("gain", "gain_over_native"),
                ("gain_without_copy", "gain_over_native_without_copy"),
                ("copy_interaction", "copy_interaction"),
            )
        }
        check(
            abs(
                change[name]["gain"]["mean"]
                - (
                    control["effects"][name]["gated"]["mean"]
                    - result["effects"][name]["gated"]["mean"]
                )
            )
            < 1e-10,
            "unpaired loss",
        )
    return dict(
        suffix=control,
        cued=result,
        cued_gain_over_suffix=change,
        long_matches=sum(sum(row["long_match"]) for row in rows),
        long_only=contrasts["redirected"],
        changed_documents=contrasts["changed_documents"],
    )


@torch.inference_mode()
def run(
    root,
    pilot,
    step,
    arm,
    expected,
    private,
    receipt=None,
    replay=False,
    source=None,
    pin=None,
):
    check(
        step in (2048, 6144, 8834)
        and (step == 2048) == (source is not None) == (pin is not None),
        "unregistered checkpoint or source",
    )
    path, base, docs, gpu = parent.verified(root, pilot, step, arm, expected)
    previous = None
    if step == 2048:
        previous, reference = first.regrade.source(
            root, pilot, arm, expected, source, pin
        )
        check(reference["binding"] == base, "reference changed")
    header = dict(
        control=first.VERSION,
        policy=VERSION,
        implementation=signature(),
        source=pin,
        binding=base,
    )
    if not replay:
        private.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not (private / "bind.json").exists():
            check(
                not private.is_symlink()
                and not any(private.iterdir())
                and receipt is None,
                "unexpected prior files",
            )
            custody.emit(private / "bind.json", header)
    prior, chain = parent.snapshot(private, receipt, replay)
    check(prior[0] == header, "changed sources")
    if not replay and len(prior) < len(parent.FILES):
        net, identity = load(path, expected, 16384)
        check(identity == base["identity"], "checkpoint changed")
        suffix, cued = first.reader.view(net), reader.view(net)
    rows = []
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for i, d in enumerate(docs):
            old = None if previous is None else previous[i]
            if i + 1 < len(prior):
                entry = prior[i + 1]
            else:
                check(not replay, "incomplete replay")
                x = parent.layout.dev._tensor(net, d[None, :])
                item = document(net, suffix, cued, x, old)
                verify(item, old)
                entry = dict(ordinal=i, data=item)
                dest = private / parent.FILES[i + 1]
                custody.emit(dest, entry)
                check(custody.consume(chain, dest) == entry, "changed write")
                print(
                    i + 1,
                    "documents complete receipt=" + chain.hexdigest(),
                    file=sys.stderr,
                    flush=True,
                )
            check(
                set(entry) == {"ordinal", "data"}
                and type(entry["ordinal"]) is int
                and entry["ordinal"] == i,
                "document mismatch",
            )
            verify(entry["data"], old)
            rows.append(entry["data"])
    results = summarize(rows)
    if previous is not None:
        check(results["suffix"] == effects.summarize(previous), "prior replay changed")
    return dict(
        registration=header,
        split="development",
        measurement="direct",
        receipt=chain.hexdigest(),
        native_check=parent.reconcile([r["cued"] for r in rows], gpu),
        results=results,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("root", "pilot", "private"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--step", type=int, choices=(2048, 6144, 8834), required=True)
    cli.add_argument("--arm", choices=("F1", "F2"), required=True)
    cli.add_argument("--expected", required=True)
    cli.add_argument("--receipt")
    cli.add_argument("--replay", action="store_true")
    cli.add_argument("--source", type=Path)
    cli.add_argument("--pin")
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(**vars(cli.parse_args())), indent=2, sort_keys=True, allow_nan=False
        )
    )
