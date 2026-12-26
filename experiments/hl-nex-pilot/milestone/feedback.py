"""FP32 intervention checks on the same development panel. Private per-window files."""

import argparse
import math
from pathlib import Path

import torch
from compare import REPS, SEED, load_parts, read, require, summarize
from laland.hl_checkpoint import model_at, publish
from laland.hl_config import digest
from laland.hl_data import Corpus, domain, validation_windows
from laland.hl_objective import chunk_ce, group_batch
from laland.hl_train import batch_args

MODES = ["full", "zero_gate", "shuffle", "no_history"]


@torch.no_grad()
def inspect_group(pair, run, group):
    ids, valid, docs, offsets, seed, draw = batch_args(group, torch.device("cpu"), run, 0)
    result = {}
    for mode in MODES:
        state = pair.initial(len(ids), docs, offsets, seed, draw)
        capture = {}
        hooks = []
        if mode == "full":

            def save_mid(layer, args, output):
                capture["mid"] = output[0]

            def save_post(layer, args):
                capture["post"] = args[0]

            hooks = [
                pair.low.early[-1].register_forward_hook(save_mid),
                pair.low.late[0].register_forward_pre_hook(save_post),
            ]
        try:
            h, _, _, plan = pair.hidden(ids, state, False, control=None if mode == "full" else mode)
        finally:
            for hook in hooks:
                hook.remove()
        if mode == "full":
            mid, post = capture["mid"], capture["post"]
            projection = pair.high.feedback(plan).flatten(1, 2)[:, : ids.shape[1]]
            feedback = projection * pair.high.gate.tanh() * pair.gate_scale
            torch.testing.assert_close(post, mid + feedback)
            for key, x in (("mid", mid), ("projection", projection), ("feedback", feedback)):
                active = x[:, :-1][valid[:, 1:]]
                result[key] = float(active.double().square().sum())
            result["elements"] = int(valid[:, 1:].sum()) * mid.shape[-1]
        ce = chunk_ce(h, pair.low.text_weight, ids, valid, chunk=256)
        require(bool(torch.isfinite(ce).all()), "nonfinite CE")
        result[mode] = ce.tolist()
    return result


def main(checkpoint, store, out):
    corpus = Corpus(store)
    pair, manifest = model_at(checkpoint)
    run = manifest["run"]
    require(
        run["variant"] == "iterative"
        and run["history"]
        and run["seed"] == 42
        and run["data"] == corpus.digest
        and run["branch"] == 954
        and manifest["gate_scale"] == 1,
        "wrong checkpoint",
    )
    out.mkdir(exist_ok=True)
    windows = validation_windows(corpus, "dev", 32)
    require(len(windows) == 32, "short panel")
    totals = dict(mid=0.0, projection=0.0, feedback=0.0, elements=0)
    for index in windows:
        path = out / f"part-{index}.json"
        if not path.exists():
            rows = []
            sums = dict.fromkeys(totals, 0)
            for group in group_batch(corpus.window(index, "dev"), bounded=True).values():
                values = inspect_group(pair, run, group)
                for key in sums:
                    sums[key] += values[key]
                for j, piece in enumerate(group):
                    n = int(sum(piece["active"][1:]))
                    if n:
                        rows.append(
                            dict(
                                window=index,
                                doc=digest(piece["document"]),
                                offset=piece["offset"],
                                mask=digest(piece["active"].tolist()),
                                domain=domain(piece["source"]),
                                n=n,
                                **{m: values[m][j] for m in MODES},
                            )
                        )
            publish(
                path,
                dict(
                    step=manifest["step"],
                    model=digest(manifest),
                    data=run["data"],
                    foundation=run["foundation"],
                    reference=manifest["validation"],
                    windows=[index],
                    rows=rows,
                    sums=sums,
                ),
            )
        entry = read(path)
        require(entry["model"] == digest(manifest) and entry["windows"] == [index], "wrong partial")
        for key in totals:
            totals[key] += entry["sums"][key]
        print(manifest["step"], index, flush=True)
    _, samples = load_parts(out, MODES)
    require(totals["elements"] == sum(k[-1] for k in samples) * run["config"]["low"][0], "mask")
    rms = {k: math.sqrt(totals[k] / totals["elements"]) for k in ("mid", "projection", "feedback")}
    publish(
        out / "aggregate.json",
        dict(
            step=manifest["step"],
            precision="CPU FP32",
            windows=32,
            seed=SEED,
            replicates=REPS,
            scores=summarize(samples, MODES),
            rms=rms,
            feedback_to_mid=rms["feedback"] / rms["mid"],
            gate_multiplier=float(pair.high.gate.detach().tanh()) * pair.gate_scale,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("checkpoint", "store", "out"):
        parser.add_argument(key, type=Path)
    main(**vars(parser.parse_args()))
