"""Offline replay from authenticated training histories. No model loading or job changes."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

from cache_131 import run as parent
from cache_131 import engine
import cache_131_stats as original
from donor_65.members import sha
from source_131 import LENGTH, STEPS, TARGETS
from source_131 import run as observed
import source_131_verify as verify
from window_gain import digest
from . import summarize, workload, TOL, DRAW_COUNT, require

HERE = Path(__file__).resolve().parent
PLAN = "b8036a787e6eecc3e126c16168eaa6a84e2baa566d37d2c10a933595854a6529"
BASELINE = "aa89a9ac1e452ac072135a741cd8725804d246d2eadc48162390fd4c9073416f"


def originals(root, pilot, step, private, source, receipt):
    witness, text, native, ref = parent.endpoint(
        root, pilot, step, private, source, receipt
    )
    public, channels = verify._read(
        private, observed.HERE / "evidence" / f"step-{step}.json", source, receipt
    )
    archive, chain = observed.snapshot(private, receipt, True)
    require(chain.hexdigest() == receipt)
    raw = np.concatenate(
        [observed.decode(i, r)[0] for i, r in enumerate(archive[1:])], axis=0
    )
    short, long = raw[:, 2].reshape(36, 2, 256), raw[:, 6].reshape(36, 2, 256)
    first = np.stack([short, long], axis=2).astype(np.float64)
    for i, where in enumerate(("short", "full")):
        delta = channels["live_feedback_" + where].reshape(36, 2, TARGETS)
        require(
            np.array_equal(native[:, :, i] + delta, first[:, :, i]),
            "first-only ablation disagrees",
        )
    require(
        public["binding"]["step"] == step
        and public["binding"]["trained"] == (65536 if step == 10882 else 131072)
    )
    return witness, text, native, first, public["results"]["effects"]["all"]


def stack_inputs(tasks):
    witnesses, text, native, first, refs = zip(*tasks, strict=True)
    require(len(tasks) in (1, 2) and len(text[0]) == 72)
    if len(tasks) == 2:
        a, b = witnesses
        require(
            text[0] == text[1]
            and a["input_roster"] == b["input_roster"]
            and a["gate_chains"] == b["gate_chains"][:-1]
        )
        require(
            all(a[k] != b[k] for k in ("profile", "checkpoint", "receipt", "source"))
        )
    ids = np.stack([np.frombuffer(t, dtype="<u4") for t in text[0]]).reshape(
        36, 2, LENGTH
    )
    return witnesses, ids, np.stack(native), np.stack(first), refs


def compare(a, b):
    for k in ("mean", "ci95"):
        require(np.allclose(a[k], b[k], rtol=0, atol=TOL), "reference score mismatch")
    for k in ("en", "math"):
        require(abs(a["by_domain"][k] - b["by_domain"][k]) < TOL, "domain mismatch")


def check_effects(scored, ref, prior):
    for k, f in [
        ("short_two", "short"),
        ("long_two", "full"),
        ("remove_at_65", "feedback_short"),
        ("remove_at_131", "feedback_full"),
        ("shorten_at_two", "length"),
    ]:
        compare(scored["none"][k], ref["live_" + f])
    for k in ("buffered", "full", "exchanged"):
        for name, arm in (("short_two", "neural65"), ("long_two", "neural131")):
            contrast = {
                "buffered": "length",
                "full": "index_gain",
                "exchanged": "identity",
            }[k]
            earlier = {
                "buffered": "posterior_length",
                "full": "posterior_gain",
                "exchanged": "posterior_swap",
            }[k]
            compare(scored[name][contrast], prior[arm][earlier])
    compare(scored["full"]["shorten_at_two"], prior["scope"]["posterior"])


def encode(native, first, values, one):
    # Neural paths 65-one, 65-two, 131-one, 131-two. Preserve native denominators.
    out = np.empty((36, 2, 4, 4, TARGETS), dtype=np.float64)
    for j, (b, cache) in enumerate(((first, one), (native, values))):
        out[:, :, j::2, 0] = b
        out[:, :, j::2, 1:] = cache[:, :, :, 1:, 2]
    return out


def analyze(tasks, reference):
    witnesses, ids, native, first, refs = stack_inputs(tasks)
    require(
        list(witnesses) == list(reference["inputs"])
        and len(reference["results"]) == len(tasks)
    )
    values, old, info = engine.analyze(ids, native)
    require(info == reference["audit"], "cache audit changed")
    one, flags, replay = engine.analyze(ids, first)
    require(
        np.array_equal(flags, old)
        and all(info[k] == replay[k] for k in ("order", "work", "counts")),
        "posting order changed",
    )
    result = []
    earlier = before = None
    for i, w in enumerate(witnesses):
        stage = w["step"]
        claim = reference["results"][i]
        args = native[i], values[i], old
        rebuilt = original.summarize(*args, previous=before)
        require(
            claim["step"] == stage
            and claim["primary"] is (stage == 11394)
            and rebuilt == claim["comparisons"],
            "unreconciled cache report",
        )
        raw = encode(native[i], first[i], values[i], one[i])
        entry = summarize(raw, earlier)
        check_effects(entry["scores"], refs[i], rebuilt["scores"])
        result.append(dict(step=stage, primary=stage == 11394, **entry))
        earlier, before = raw, args
    return dict(
        inputs=witnesses,
        results=result,
        order=info["order"],
        first_only_oracle_max=replay["max_oracle_error"],
        first_only_product_max=replay["max_product_error"],
    )


def run(root, pilot, archive, source, receipt, cache):
    require(sha(HERE / "DESIGN.md") == PLAN and torch.get_num_threads() == 1)
    require(len(archive) == len(source) == len(receipt) in (1, 2))
    steps = STEPS[: len(archive)]
    require(len(steps) == 2 or cache == BASELINE)
    reference = verify.load(parent.HERE / "evidence" / f"step-{steps[-1]}.json", cache)
    require(
        reference["version"] == "cache-131-v1"
        and reference["seed"] == 42
        and reference["design"] == parent.PLAN
        and reference["split"] == "training"
        and reference["arm"] == "F2"
        and reference["minimum_distance"] == 65537
    )
    tasks = [
        originals(root, pilot, *args)
        for args in zip(steps, archive, source, receipt, strict=True)
    ]
    measurements = analyze(tasks, reference)
    files = [
        __file__,
        HERE / "__init__.py",
        parent.__file__,
        observed.__file__,
        engine.__file__,
        engine.e.__file__,
        engine.oracle.__file__,
        parent.index.__file__,
        verify.__file__,
        verify.endpoint.__code__.co_filename,
        original.__file__,
    ]
    return dict(
        version="read-cost-131-v1",
        design=PLAN,
        cache=cache,
        code=digest([sha(Path(p)) for p in files]),
        seed=42,
        draws=DRAW_COUNT,
        domains=dict(en=3, math=33),
        pairs=36,
        targets=18432,
        tolerance=TOL,
        primary=11394,
        arm="F2",
        split="training",
        selection=False,
        work_per_recipient=workload(),
        **measurements,
    )


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    for name in ("root", "pilot"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("archive", "source", "receipt"):
        parser.add_argument(
            "--" + name,
            nargs="+",
            type=Path if name == "archive" else str,
            required=True,
        )
    parser.add_argument("--cache", required=True)
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(**vars(parser.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
