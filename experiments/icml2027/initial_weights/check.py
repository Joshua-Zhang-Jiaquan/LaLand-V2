"""Compare initialization at the actual 200M dimensions without loading data or training."""
import argparse
import gc
import hashlib
import json
from pathlib import Path

import torch
from analysis_dev import screens
from campaign import matrix
from data import check, sha
from evaluation.long_context import digest
from training import config

ARMS = ("17", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30", "31", "32", "33")
PAIRS = (
    ("17","21"), ("21","22"), ("21","23"), ("22","24"), ("23","24"),
    ("17","25"), ("21","26"), ("17","27"), ("21","28"), ("25","29"),
    ("26","30"), ("21","31"), ("21","32"), ("21","33")
)


def state(recipe):
    with torch.random.fork_rng(devices=[]), torch.device("cpu"), torch.no_grad():
        torch.manual_seed(recipe.seed)
        model = recipe.build()
        layers = model.cfg.encoder_layers
        params = {}
        count = 0
        # Align the two views of the same layers, without altering model storage.
        for name, p in model.named_parameters():
            if not model.cfg.hierarchy and name.startswith("body."):
                _, j, suffix = name.split(".",2)
                layer = int(j)
                prefix = f"encoder.{layer}." if layer < layers else f"body.{layer-layers}."
                name = prefix + suffix
            check(name not in params and p.device.type == "cpu" and p.dtype == torch.float32,
                  "ambiguous parameter or precision")
            x = p.detach().contiguous().numpy()
            params[name] = (list(x.shape), hashlib.sha256(memoryview(x).cast("B")).hexdigest())
            count += p.numel()
        return params, count


def contrast(a,b):
    common = sorted(k for k in a.keys() & b.keys() if a[k][0] == b[k][0])
    changed = [k for k in common if a[k][1] != b[k][1]]
    return dict(common=len(common), changed=len(changed), identical=a == b,
                first_unpaired=len(a)-len(common), second_unpaired=len(b)-len(common))


def run():
    check(torch.get_num_threads() == 1 and not torch.cuda.is_available(), "isolated CPU run")
    source = config.identity("research")
    check(source == screens.TRAINERS["research"], "changed initialization source")
    catalog = {k[:2]: (k,v) for k,v in matrix.catalog("17-lexical").items()}
    records = {}
    weights = {}
    for number in ARMS:
        label, arch = catalog[number]
        spec = matrix.experiment(label,arch,screens.SUBJECT)
        recipe = config.Recipe(**spec["config"])
        tensors, count = state(recipe)
        weights[number] = tensors
        records[number] = dict(recipe=digest(recipe.fixed()), unique_parameters=count,
                               tensors=len(tensors), fingerprint=digest(tensors))
        print(number,count,flush=True)
        gc.collect()
    comparisons = {a+"_"+b:contrast(weights[a],weights[b]) for a,b in PAIRS}
    return dict(arms=records, comparisons=comparisons, torch=str(torch.__version__),
                seed=42, device="cpu", source=source, observer=sha(Path(__file__)),
                trained=False, evidence="seeded-reconstruction")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    outcome=run()
    with args.out.open("x") as f:
        json.dump(outcome,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")
    print(sha(args.out))
