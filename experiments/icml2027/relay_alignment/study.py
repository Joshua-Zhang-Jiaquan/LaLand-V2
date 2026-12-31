"""Generate five paired readouts for every admitted question at a frozen checkpoint."""

import hashlib
import json
from pathlib import Path
import sys

import torch

from adaptive_postings.unigram import reader as adaptive, training
from data import check, sha
from distant_sums import custody
from distant_sums.reader import load
from evaluation import linked
from evaluation.long_context import digest
from one_index import development as original
from routing_review import linked as replay

from . import coverage, reader, effects, MODES, VERSION


def payload(source, addresses, pairs, eligible, values, attempted, ann, task):
    roles = linked.required_pages(task, ann["evidence"])
    answer = replay.map_answer(source, addresses, attempted, roles)["conditional"]
    check(tuple(addresses[-1]) == tuple(pairs), "wrong adaptive pair")
    fields = ["first", "exact", "first_nll", "causal_nll"]
    if task == "update":
        fields.append("stale")
    actual = {k: answer[k] for k in fields}
    valid = [z for z in values if z >= 0]
    changed = eligible and valid != valid[::-1]
    return dict(
        tokens=source["tokens"],
        eligible=eligible,
        reversal_changes=changed,
        values={k: actual for k in MODES},
    )


def verify_source(tokens, annotations, document):
    """Every routing and alignment decision precedes inspection of evidence labels."""
    x = torch.from_numpy(tokens.astype("int32")).reshape(1, -1, 16)
    active = torch.tensor([a["answer"][0] // 16 for a in annotations])
    choices, attempt = replay.check_paths(x, active, training, adaptive)
    grouped = torch.stack(choices, dim=2)[0].tolist()
    pages, mask, cues, _ = coverage.decide(x, active)
    info = []
    for j, (ann, sample) in enumerate(
        zip(annotations, document["scores"], strict=True)
    ):
        pair = pages[0, j].tolist()
        cue = cues[0, j].tolist()
        expected = payload(
            sample,
            grouped[j],
            pair,
            bool(mask[0, j]),
            cue,
            bool(attempt[0, j]),
            ann,
            document["meta"]["task"],
        )
        info.append((pair, cue, expected))
    return info


def generate(m, variant, meta, tokens, annotations, info):
    active = [j for j, (_, _, r) in enumerate(info) if r["eligible"]]
    if not active:
        return dict(meta=meta, rows=[r for _, _, r in info])
    task = meta["task"]
    seed = 210000 + linked.LANGUAGES.index(meta["domain"]) * 10000 + meta["id"] * 100
    previous = None
    cursor = 0
    rows = []
    for j, (ann, (pair, cue, base)) in enumerate(zip(annotations, info, strict=True)):
        # Preserve all original segment boundaries, even for skipped questions.
        a, b = ann["answer"]
        if j <= active[-1]:
            previous = m.commit(linked._tensor(m, tokens[None, cursor:a]), previous)
            cursor = a
        if not base["eligible"]:
            rows.append(base)
            continue
        bundles = reader.prepare(m, variant, previous, seed + j, pair, cue)
        old = None
        if task == "update":
            k = ann["evidence"][0]
            old = linked._tensor(m, tokens[k + 8 : k + 12])
        variants = reader.score(
            m,
            bundles,
            seed + j,
            linked._tensor(m, tokens[a:b]),
            old,
            base["values"]["actual"],
        )
        rows.append({**base, "values": variants})
    return dict(meta=meta, rows=rows)


def verify_result(result, meta, info):
    check(
        set(result) == {"meta", "rows"}
        and result["meta"] == meta
        and len(result["rows"]) == len(info) == 16,
        "incomplete document",
    )
    for row, (_, _, expected) in zip(result["rows"], info, strict=True):
        check(
            set(row) == set(expected)
            and all(
                row[k] == expected[k]
                for k in ("tokens", "eligible", "reversal_changes")
            )
            and row["values"]["actual"] == expected["values"]["actual"]
            and (expected["eligible"] or row == expected),
            "incompatible answer replay",
        )


def preflight(pilot, source, pin, expected, restoration):
    prior, receipt = original.snapshot(source, pin, False)
    check(
        receipt.hexdigest() == pin
        and prior[0] == original.header(prior[0]["identity"], expected),
        "wrong source run",
    )
    meta = prior[0]["identity"]
    check(meta["step"] == 2048 and meta["arm"] in ("F1", "F2"), "wrong study")
    here = Path(__file__).parent
    gate = replay.verify([Path(p) for p in restoration], RESTORED)
    check(gate["admit"], "missing coverage qualification")
    cover = sha(here / "evidence" / "coverage.json")
    check(
        cover == "c4fc703a717296c7584e30d064ebedc0faed81e519cd01fd6eb91b19985fbd9a",
        "different activation measurements",
    )
    registered = dict(
        coverage=cover,
        version=VERSION,
        source=prior[0],
        source_receipt=pin,
        training=digest(gate),
        analysis=digest(
            [
                sha(here / "DESIGN.md"),
                *[
                    sha(here / p)
                    for p in (
                        "__init__.py",
                        "cue.py",
                        "coverage.py",
                        "effects.py",
                        "reader.py",
                        "study.py",
                    )
                ],
                sha(replay.__file__),
                sha(replay.original.__file__),
                sha(Path(replay.__file__).parent / "training.py"),
                sha(Path(replay.__file__).parent / "__init__.py"),
                sha(linked.__file__),
                *[
                    sha(p)
                    for d in (
                        Path(adaptive.__file__).parent.parent,
                        Path(adaptive.__file__).parent,
                    )
                    for p in sorted(d.glob("*.py"))
                ],
            ]
        ),
    )
    roster = list(linked.documents(pilot, 0, 1))
    check(
        len(roster) == 32
        and linked._commitment([m for m, _, _ in roster]) == linked.BINDINGS,
        "incorrect linked panel",
    )
    return registered, roster, prior


RESTORED = "debb6cd3b5be194ded21b603c42da9bf8f5bbca9f0f20b3b01cd4ff805ea1ede"


@torch.inference_mode()
def evaluate(
    pilot, source, pin, expected, restoration, private, checkpoint=None, receipt=None
):
    registered, roster, prior = preflight(pilot, source, pin, expected, restoration)
    writing = checkpoint is not None
    if writing:
        private.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not (private / "bind.json").exists():
            check(
                not private.is_symlink()
                and not any(private.iterdir())
                and receipt is None,
                "wrong private directory",
            )
            custody.emit(private / "bind.json", registered)
    cache, chain = original.snapshot(private, receipt, writing)
    check(cache[0] == registered, "wrong model, source, or code")
    if writing:
        native, identity = load(checkpoint, expected, 16384)
        check(identity == registered["source"]["identity"], "different model")
        variant = adaptive.view(native)
    records = []
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for i, ((meta, tokens, annotations), source_doc) in enumerate(
            zip(roster, prior[1:], strict=True), 1
        ):
            original.validate(source_doc, meta, annotations)
            info = verify_source(tokens, annotations, source_doc)
            if i < len(cache):
                result = cache[i]
            else:
                check(writing, "incomplete study")
                result = generate(native, variant, meta, tokens, annotations, info)
            verify_result(result, meta, info)
            if i >= len(cache):
                path = private / original.FILES[i]
                custody.emit(path, result)
                check(
                    custody.consume(chain, path) == result,
                    "different response readback",
                )
                print(
                    i,
                    "documents complete receipt=" + chain.hexdigest(),
                    file=sys.stderr,
                    flush=True,
                )
            records.append(result)
    tasks = {k: effects.aggregate(records, k) for k in linked.TASKS}
    check(sum(t["tokens"] for t in tasks.values()) == 1999, "different linked coverage")
    return dict(
        registration=registered,
        split="development",
        tasks=tasks,
        draws=10000,
        receipt=chain.hexdigest(),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "source", "private"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--restoration", nargs=3, type=Path, required=True)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--expected", required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--receipt")
    torch.set_num_threads(1)
    print(
        json.dumps(
            evaluate(**vars(parser.parse_args())),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
