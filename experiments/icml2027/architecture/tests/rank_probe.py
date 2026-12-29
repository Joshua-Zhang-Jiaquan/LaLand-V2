"""Synthetic-only challenge of page-rank priors, lexical routing and slot shift."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.nn.utils import parametrize

import architecture
from architecture.tests import distinct_probe
from architecture.tests.lexical_probe import Lexical


class SharedPage(nn.Module):
    """Represent both pages using one set of learned in-page offsets."""

    def __init__(self, axis):
        super().__init__()
        self.axis = axis

    def forward(self, weight):
        return torch.cat((weight, weight), self.axis)

    def right_inverse(self, initial):
        return initial.chunk(2, self.axis)[0].clone()


def tie_head(head):
    parametrize.register_parametrization(head, "source", SharedPage(0))
    parametrize.register_parametrization(head, "relative", SharedPage(1))


def shift_sources(ids, seed):
    # Perturb the fixture before the model sees it. Move every potential source
    # together with its reply, with no knowledge of which binding is queried.
    x = ids.view(len(ids), -1, 32).clone()
    generator = torch.Generator().manual_seed(seed)
    shifts = torch.randint(1, 5, x.shape[:2], generator=generator)
    shifts[:, 6::3] = 0
    idx = (torch.arange(16) - shifts[..., None]) % 16
    x[:, :, :16] = x[:, :, :16].gather(2, idx)
    return x.flatten(1)


def lexical_selection(router, prefix, mode):
    for x in prefix.numpy():
        pages = x.reshape(-1, 16)
        router.build(pages)
        for key in mode:
            router.boundary = key == "boundary"
            mode[key].append(router.query(pages)[:2].tolist())
    return {key: torch.tensor(value, dtype=torch.long).unsqueeze(1) for key, value in mode.items()}


@torch.inference_mode()
def evaluate(model, shifted, seed=900000):
    model.eval()
    lexical = Lexical()
    records = {}
    for i in range(0, 128, 8):
        ids, _, gold_pages = distinct_probe.streams(seed + i)
        if shifted:
            ids = shift_sources(ids, seed + i + 7900)
        prefix = ids[:, :-32]
        candidates = lexical_selection(lexical, prefix, {"uniform": [], "boundary": []})
        state = model.commit(prefix)
        seeds = list(range(seed + i, seed + i + 8))
        live = model.predict(state, seed=seeds)
        # Labels below are used only for scoring and the two marked oracle arms.
        target = ids[:, -32:-28]
        required = gold_pages[:, -1, :1]
        other = torch.where(live[2][:, :1] == required, live[2][:, 1:], live[2][:, :1])
        correct = torch.cat((required, other), 1).unsqueeze(1)
        reads = {"live": live}
        for key, pages in [
            *candidates.items(),
            ("correct_first", correct),
            ("correct_second", correct.flip(-1)),
        ]:
            reads[key] = model.predict(state, seed=seeds, diagnostics={"force": pages})
        for name, (first, y, pages, _) in reads.items():
            measures = distinct_probe.summary(first, y, target)
            rank = (pages == required).float()
            records.setdefault(name, []).append(torch.cat((rank, measures), 1))
    output = {}
    for key, values in records.items():
        data = torch.cat(values)
        counts = {}
        for i, name in enumerate(
            ("hit_first", "hit_second", "first_accuracy", "token_accuracy", "exact", "first_nll")
        ):
            counts[name] = float(data[:, i].mean())
        counts["exact_first_rank"] = float((data[:, 0] * data[:, 4]).mean())
        counts["exact_second_rank"] = float((data[:, 1] * data[:, 4]).mean())
        output[key] = counts
    return output


def run(tied):
    factory = architecture.build_model
    captured = []

    def model(c):
        net = factory(c)
        if tied:
            tie_head(net.copy_head)
        captured.append(net)
        return net

    with patch.object(architecture, "build_model", model):
        run = distinct_probe.run(400)
    if not tied:
        frozen = Path(__file__).resolve().parents[1] / "evidence/distinct_probe.json"
        expected = json.loads(frozen.read_text())
        if any(run[k] != v for k, v in expected.items() if k != "torch"):
            raise ArithmeticError("the untied reference did not reproduce")
    net = captured[0]
    result = {
        "tied": tied,
        "training": run,
        "same_layout": evaluate(net, False),
        "source_shifted": evaluate(net, True),
    }
    for case in ("same_layout", "source_shifted"):
        print(
            json.dumps(
                {
                    "tied": tied,
                    "condition": case,
                    "exact": {k: r["exact"] for k, r in result[case].items()},
                }
            ),
            flush=True,
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tied", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError("use a new synthetic measurement path")
    args.out.write_text(
        json.dumps(run(args.tied), sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
