"""Conditional deployment and higher-cost information controls on fixed development data."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from contiguous_gate.effects import DRAWS, DOMAINS, N, require, summarize
from donor_65.members import read
from donor_65.members import sha
from .policy import choices, hindsight, mixture

HERE = Path(__file__).resolve().parent
PANEL = "455dda4029b34952ab08e18054c56c4d6c31255749b4ebe0930af63812ab2c50"
PINS = {
    "F2-8834": "53e5a73b460d293c65959f43f348ac7dc5fd6c5e49abf5d28bab8ffb995b3543",
    "F1-8834": "2d6e151aa9c80b9e448b17940a132f11775758d2a0afe8895f3ee3834fb0091a",
    "F2-2048": "f78591dca48ebf44ff1fe463a7f3dc052e7e4b77411695c378f6ae1f02c9273c",
}
TOTAL = N * 4


def load(base, name):
    path = HERE.parent / "cued_gate" / "evidence" / f"bothgates-{name}.json"
    agg = read(path, PINS[name])
    header = agg["registration"]["binding"]
    ident = header["identity"]
    require(
        agg["split"] == "development"
        and header["panel"] == PANEL
        and ident["seed"] == 42
        and ident["cycle"] == 4
        and f'{ident["arm"]}-{ident["step"]}' == name,
        "wrong panel or reader",
    )
    folder = base / f"bothgates-{name}"
    files = ["bind.json"] + [f"doc-{k:03d}.json" for k in range(TOTAL)]
    require(
        not folder.is_symlink()
        and {f.name for f in folder.glob("*.json")} == set(files),
        "wrong archive",
    )
    chain = sha256()
    rows = []
    for i, f in enumerate(files):
        file = folder / f
        require(file.is_file() and not file.is_symlink(), "redirected archive member")
        buf = file.read_bytes()
        chain.update(f"{sha256(buf).hexdigest()}  {f}\n".encode())
        obj = json.loads(buf)
        if i == 0:
            require(obj == agg["registration"], "wrong source")
            continue
        require(
            obj["ordinal"] == i - 1
            and set(obj["data"]) == {"cued", "suffix", "long_match"},
            "shuffled or incomplete",
        )
        rows.append(obj["data"])
    require(chain.hexdigest() == agg["receipt"], "wrong private scores")
    for k in ("suffix", "cued"):
        values = [v[k] for v in rows]
        require(summarize(values) == agg["results"][k], "source replay disagreement")
    return rows


def assigned(rows):
    labels = np.asarray([v["cued"]["group"] for v in rows])
    g = np.asarray([v["suffix"]["group"] for v in rows])
    match = np.asarray([v["long_match"] for v in rows])
    require(
        labels.shape == g.shape == match.shape == (TOTAL, 8)
        and match.dtype.kind == "b"
        and np.array_equal(labels, np.where(match, 1, g)),
        "changed prefix cue",
    )

    def extract(which):
        primary, control = (
            np.asarray([r[k][which] for r in rows], dtype=np.float64)
            for k in ("cued", "suffix")
        )
        require(
            np.array_equal(primary[:, :, :2], control[:, :, :2])
            and np.array_equal(primary[labels == 2], control[labels == 2]),
            "changed observations",
        )
        return primary, control[:, :, 2, 0]

    mean, terminal = extract("mean")
    start, terminal_first = extract("first")
    short, native, cued = (32 * mean[:, :, i, 0] for i in range(3))
    short_first, native_first, cued_first = (start[:, :, i, 0] for i in range(3))
    select = choices(labels, mean[:, :, 1:] * 32)
    immediate = choices(labels, mean[:, :, 1:] * 32, immediate=True)
    both = hindsight(native, cued)

    def chosen(take):
        return np.where(take, native, cued), np.where(take, native_first, cued_first)

    remote, remote_first, regret = mixture(native, cued, native_first, cued_first)
    dual, dual_first, span_regret = mixture(short, cued, short_first, cued_first)
    records = dict(
        native=(native, native_first),
        short=(short, short_first),
        cued=(cued, cued_first),
        terminal=(32 * terminal, terminal_first),
        state=chosen(select),
        immediate=chosen(immediate),
        both_previous=chosen(both),
        address_mix=(remote, remote_first),
        context_mix=(dual, dual_first),
    )
    summary = dict(
        weak=int((labels == 2).sum()),
        restored=int((select & (labels == 2)).sum()),
        initial_restored=int((select[:, 0] & (labels[:, 0] == 2)).sum()),
        restored_documents=int((select & (labels == 2)).any(1).sum()),
        different_from_immediate=int((select != immediate).sum()),
        max_sequence_regret=dict(
            address=float(regret.max()), context=float(span_regret.max())
        ),
    )
    return records, summary, (labels, g, match)


def bootstrap():
    rng = np.random.default_rng(42)
    return rng.multinomial(N, np.full(N, 1 / N), size=(DRAWS, 4))


def contrast(values, weights):
    require(values.shape == (TOTAL,) and np.isfinite(values).all(), "bad comparison")
    members = values.reshape(4, N)
    samples = sum(weights[:, d, :] @ members[d] for d in range(4)) / (4 * N)
    return dict(
        mean=float(values.mean()),
        ci95=np.quantile(samples, [0.025, 0.975]).tolist(),
        improved=int((values > 1e-12).sum()),
        worse=int((values < -1e-12).sum()),
        domains=dict(zip(DOMAINS, members.mean(1).tolist(), strict=True)),
    )


def summarize_policy(records, weights):
    output = {}
    for slot in ("all", "first", "later"):
        means = {}
        for k, (total, initial) in records.items():
            blocks = {
                "all": total / 32,
                "first": initial,
                "later": (total - initial) / 31,
            }[slot]
            means[k] = blocks.mean(axis=1)
        compare = {
            k + "_minus_state": v - means["state"]
            for k, v in means.items()
            if k != "state"
        }
        for base, alternative in (
            ("cued", "both_previous"),
            ("native", "address_mix"),
            ("cued", "address_mix"),
            ("short", "context_mix"),
            ("cued", "context_mix"),
            ("short", "cued"),
        ):
            compare[base + "_minus_" + alternative] = means[base] - means[alternative]
        output[slot] = dict(
            nll={k: float(v.mean()) for k, v in means.items()},
            gains={k: contrast(v, weights) for k, v in compare.items()},
        )
    return output


def run(archive):
    weights = bootstrap()
    output = {}
    first = None
    for name in PINS:
        records, details, cues = assigned(load(archive, name))
        if first is not None:
            require(
                all(np.array_equal(a, b) for a, b in zip(cues, first, strict=True)),
                "prefix policies differ",
            )
        first = cues
        output[name] = dict(usage=details, **summarize_policy(records, weights))
    intervals = output["F2-8834"]["all"]["gains"]
    passed = all(
        intervals[control + "_minus_state"]["ci95"][0] > 0
        for control in ("native", "cued", "short", "immediate")
    )
    return dict(
        scope="exploratory_development",
        pin=PINS,
        design=sha(HERE / "DESIGN.md"),
        code={n: sha(HERE / n) for n in ("analysis.py", "policy.py")},
        panel=PANEL,
        seed=42,
        draws=DRAWS,
        documents=TOTAL,
        targets=TOTAL * 256,
        eligible_for_direct_checks=passed,
        results=output,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--archive", type=Path, required=True)
    print(
        json.dumps(
            run(**vars(p.parse_args())), indent=2, sort_keys=True, allow_nan=False
        )
    )
