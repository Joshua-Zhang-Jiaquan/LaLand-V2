"""Measure deployed lexical gating and compare it with frozen address interventions."""

import argparse
import json
from pathlib import Path
import sys

import torch

from data import check, sha
from distant_sums import custody
from distant_sums.reader import load
from evaluation.long_context import digest
from remote_cues import __main__ as parent
from remote_cues import intervention

from . import reader, lookup, effects, regrade, VERSION


def signature():
    here = Path(__file__).parent
    paths = (
        __file__,
        reader.__file__,
        lookup.__file__,
        effects.__file__,
        regrade.__file__,
        here / "DESIGN.md",
        here / "__init__.py",
        reader.base.__file__,
        reader.bind.__code__.co_filename,
    )
    return digest([sha(p) for p in paths])


@torch.inference_mode()
def document(m, v, x, prior=None, *, state=None):
    """Commit the clean full history once, before applying any changed address."""
    size = x.size(1)
    check(
        size > 4096
        and size % 256 == 0
        and x.shape == (1, size)
        and x.dtype == torch.long
        and not m.training
        and not v.training
        and m.cfg.location == "local"
        and m.cfg.decoder == "ar"
        and m.cfg.correction == "surviving"
        and v.cfg.address_policy == VERSION,
        "invalid gate input",
    )
    suffix = 256
    y = x[:, -suffix:].view(1, 8, 32)
    if state is None:
        state = v.commit(x[:, :-suffix])
    angles = v.rotation(y, size - suffix)
    info = {}
    plan, bank, pages, _, _ = v.prepare(
        y, angles, False, False, state, diagnostics=info
    )
    h, _, mass = v.denoise(y, y.new_ones((1, 8)), angles, plan, bank)
    check(torch.isfinite(mass).all(), "nonfinite state")
    native = info["native_pair"]
    local = info["local_pair"]
    group = intervention.buckets(x, native, 4096, suffix)
    gate = group == 2
    check(
        torch.equal(info["remote_match"], group == 1)
        and torch.equal(info["redirected"], gate)
        and torch.equal((local != native).any(-1), group != 0)
        and torch.equal(pages, torch.where(gate[..., None], local, native)),
        "mismatched local or remote admission",
    )
    include = torch.ones_like(gate)
    live = intervention.losses(v, h, bank, y, include).view(8, 32, 2)
    if prior is not None:
        # At 2,048 the old native and short scores are already independently
        # pinned. Compute the whole new policy directly. Check every retained
        # block statistic and first score, with and without copying.
        effects.validate(prior)
        check(
            group[0].tolist() == prior["group"]
            and gate[0].tolist() == prior["redirected"],
            "changed address grouping",
        )
        for name, array in (
            ("first", live[:, 0].double()),
            ("mean", live.double().mean(1)),
        ):
            check(
                torch.equal(
                    torch.tensor(prior[name], dtype=torch.float64)[:, 2], array
                ),
                "deployed readout did not reproduce the frozen intervention",
            )
        return prior
    _, short, short_bank, short_h = intervention.prepare(m, x[:, -4096:], suffix)
    check(torch.equal(short + (size - 4096) // 16, local), "cropped index differs")
    cropped = intervention.losses(m, short_h, short_bank, y, include).view_as(live)
    _, original, base, hidden = intervention.prepare(m, x, suffix, prefix=state)
    check(
        torch.equal(original, native) and torch.equal(hidden[~gate], h[~gate]),
        "prefix parity failed",
    )
    for a, b in zip((*bank[:5], *bank[5]), (*base[:5], *base[5]), strict=True):
        check(torch.equal(a[~gate], b[~gate]), "changed bank on a bypass")
    full = intervention.losses(m, hidden, base, y, include).view_as(live)
    check(torch.equal(live[~gate[0]], full[~gate[0]]), "changed loss on a bypass")
    values = torch.stack([cropped, full, live], 1).double()
    record = dict(
        group=group[0].tolist(),
        redirected=gate[0].tolist(),
        mean=values.mean(2).tolist(),
        first=values[:, :, 0, :].tolist(),
    )
    effects.validate(record)
    return record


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
        "wrong registration",
    )
    path, base, docs, gpu = parent.verified(root, pilot, step, arm, expected)
    previous = None
    if step == 2048:
        previous, reference = regrade.source(root, pilot, arm, expected, source, pin)
        check(reference["binding"] == base, "wrong source reader")
    header = dict(policy=VERSION, implementation=signature(), control=pin, binding=base)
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
    check(prior[0] == header, "changed source or code")
    if not replay and len(prior) < len(parent.FILES):
        net, identity = load(path, expected, 16384)
        check(identity == base["identity"], "checkpoint changed")
        variant = reader.view(net)
    rows = []
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for i, d in enumerate(docs):
            old = None if previous is None else previous[i]
            if i + 1 < len(prior):
                entry = prior[i + 1]
            else:
                check(not replay, "incomplete scores")
                item = document(
                    net, variant, parent.layout.dev._tensor(net, d[None, :]), old
                )
                entry = dict(ordinal=i, data=item)
                dest = private / parent.FILES[i + 1]
                custody.emit(dest, entry)
                check(custody.consume(chain, dest) == entry, "write mismatch")
                print(
                    i + 1,
                    "documents complete receipt=" + chain.hexdigest(),
                    file=sys.stderr,
                    flush=True,
                )
            check(
                set(entry) == {"data", "ordinal"}
                and type(entry["ordinal"]) is int
                and entry["ordinal"] == i
                and (old is None or old == entry["data"]),
                "record mismatch",
            )
            effects.validate(entry["data"])
            rows.append(entry["data"])
    result = effects.summarize(rows)
    if previous is not None:
        check(result == effects.summarize(previous), "spliced scores changed")
    return dict(
        registration=header,
        measurement="direct",
        split="development",
        receipt=chain.hexdigest(),
        native_check=parent.reconcile(rows, gpu),
        result=result,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "pilot", "private"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--arm", choices=("F2", "F1"), required=True)
    cli.add_argument("--expected", required=True)
    cli.add_argument("--step", type=int, choices=(2048, 6144, 8834), required=True)
    cli.add_argument("--receipt")
    cli.add_argument("--source", type=Path)
    cli.add_argument("--pin")
    cli.add_argument("--replay", action="store_true")
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(**vars(cli.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
